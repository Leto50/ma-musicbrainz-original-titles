"""Format Apple Music results at the Music Assistant API boundary."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Iterator, MutableMapping
from dataclasses import replace
from functools import wraps
from itertools import batched
from typing import TYPE_CHECKING, Any

from music_assistant.helpers.api import APICommandHandler
from music_assistant.helpers.external_ids import is_valid_barcode
from music_assistant_models.auth import Scope
from music_assistant_models.enums import ExternalID, MediaType
from music_assistant_models.media_items import (
    Album,
    Artist,
    ItemMapping,
    SearchResults,
    Track,
    UniqueList,
)

from .events import LiveDisplay
from .lookups import (
    LOOKUP_ERRORS,
    AlbumLinks,
    Release,
    apple_item,
    apple_relations,
    lookup_releases,
    one_id,
)
from .matching import album_title, has_cjk, japanese_name
from .presentation import APPLE, DisplayNames, album_key, media_key
from .tracks import display_tracks

if TYPE_CHECKING:
    import logging

    from music_assistant.mass import MusicAssistant
    from music_assistant.providers.musicbrainz.api_client import MusicBrainzAPIClient

MEDIA_READS = {Scope.LIBRARY_READ, Scope.PLAYERS_READ, Scope.QUEUES_READ}


class DisplayCommands(MutableMapping[str, APICommandHandler]):
    """Look up media reads through a display wrapper, including later registrations."""

    def __init__(self, view: CatalogDisplay) -> None:
        self.view = view
        self.original = view.mass.command_handlers
        self.wrapped: dict[str, tuple[APICommandHandler, APICommandHandler]] = {}

    def __getitem__(self, key: str) -> APICommandHandler:
        handler = self.original[key]
        if not handler.authenticated or handler.required_scope not in MEDIA_READS:
            return handler
        if (cached := self.wrapped.get(key)) and cached[0] is handler:
            return cached[1]
        # Preserve argument parsing, aliases, permissions and impersonation.
        wrapped = replace(handler, target=self.view._wrap(handler))
        self.wrapped[key] = handler, wrapped
        return wrapped

    def __setitem__(self, key: str, handler: APICommandHandler) -> None:
        self.original[key] = handler
        self.wrapped.pop(key, None)

    def __delitem__(self, key: str) -> None:
        del self.original[key]
        self.wrapped.pop(key, None)

    def __iter__(self) -> Iterator[str]:
        return iter(self.original)

    def __len__(self) -> int:
        return len(self.original)


def official_editions(hits: list[Release]) -> list[Release]:
    """Require one release group and one set of credits, ignoring unofficial translations."""
    editions = [r for r in hits if r.get("status") == "Official"]
    groups = {(r.get("release-group") or {}).get("id") for r in editions}
    credits = {tuple(c["artist"]["id"] for c in r.get("artist-credit", [])) for r in editions}
    if len(groups) != 1 or None in groups or len(credits) != 1 or () in credits:
        return []
    return editions


def catalog_title(album: Album, editions: list[Release], japanese_artist: bool) -> str:
    """Prefer a Japanese edition name, then an agreed original release-group title."""
    if not editions or has_cjk(album.name):
        return album.name
    jp = [
        r
        for r in editions
        if japanese_name(
            r["title"],
            japanese_artist or (r.get("text-representation") or {}).get("language") == "jpn",
        )
    ]
    if not jp:
        # Some Apple editions are entirely romanized, even on MusicBrainz.
        jp = [dict(r, title=r["release-group"]["title"]) for r in editions]
    name = album_title(
        album.name,
        jp,
        jp_recording=False,
        japanese_artist=japanese_artist,
        release_id=album.mbid,
        group_id=album.get_external_id(ExternalID.MB_RELEASEGROUP),
    )
    if not name:
        return album.name
    # Music Assistant displays its version field separately.
    suffix = re.search(r"\s*\(([^()]+)\)$", name)
    if suffix and suffix[1].casefold() in album.version.casefold():
        name = name[: suffix.start()]
    return name or album.name


class CatalogDisplay:
    """Format outgoing media without changing provider objects or playback state."""

    def __init__(
        self, mass: MusicAssistant, client: MusicBrainzAPIClient, logger: logging.Logger
    ) -> None:
        self.mass = mass
        self.client = client
        self.logger = logger
        self.names = DisplayNames(mass)
        self.live: LiveDisplay | None = None
        self._commands: DisplayCommands | None = None

    def install(self) -> None:
        if self._commands is not None:
            return
        # Both HTTP and WebSocket requests resolve handlers from this registry.
        self._commands = DisplayCommands(self)
        self.mass.command_handlers = self._commands
        if getattr(self.mass, "webserver", None):
            self.live = LiveDisplay(self)
            self.live.install()
        self.logger.info("Apple Music display active on media read responses")

    def uninstall(self) -> None:
        if self.live:
            self.live.uninstall()
            self.live = None
        if self._commands is not None:
            if self.mass.command_handlers is self._commands:
                self.mass.command_handlers = self._commands.original
            self._commands = None

    def _wrap(self, handler: APICommandHandler):
        if inspect.isasyncgenfunction(handler.target):

            @wraps(handler.target)
            async def stream(*args: Any, **kwargs: Any):
                # Preserve the playlist generator and cap memory independently of its length.
                remaining = 13.0
                loop = asyncio.get_running_loop()
                batch = []
                async for item in handler.target(*args, **kwargs):
                    batch.append(item)
                    # Buffer only music rows. Other streams (such as podcast
                    # episodes) must be able to yield their first item immediately.
                    if len(batch) < 96 and isinstance(item, (Track, Album, Artist, ItemMapping)):
                        continue
                    start = loop.time()
                    page = await self.format(batch, budget=remaining)
                    remaining -= loop.time() - start
                    for shown in page:
                        yield shown
                    batch = []
                if batch:
                    for shown in await self.format(batch, budget=remaining):
                        yield shown

            return stream

        @wraps(handler.target)
        async def display(*args: Any, **kwargs: Any) -> Any:
            result = handler.target(*args, **kwargs)
            if inspect.isawaitable(result):
                result = await result
            artist_id = None
            # A discography can carry only a text credit. A request to the artist
            # controller can supply the missing Apple artist ID for those albums.
            owner = getattr(handler.target, "__self__", None)
            if (
                owner is not None
                and owner is self.mass.music.artists
                and isinstance(result, (list, tuple))
                and any(isinstance(item, Album) for item in result)
            ):
                params = handler.signature.bind(*args, **kwargs).arguments
                provider = params.get("provider_instance_id_or_domain")
                if isinstance(provider, str) and provider.partition("--")[0] == APPLE:
                    if isinstance(request_id := params.get("item_id"), str):
                        artist_id = request_id
            return await self.format(result, artist_id)

        return display

    async def format(
        self,
        result: Any,
        artist_id: str | None = None,
        *,
        budget: float = 13.0,
    ) -> Any:
        try:
            # Keep type-ahead searches local, whatever command returned the results.
            if budget > 0 and not isinstance(result, SearchResults):
                async with asyncio.timeout(budget):
                    await self.prepare(result, artist_id)
        except LOOKUP_ERRORS as error:
            self.logger.debug("Partial MusicBrainz display lookup: %s", error)
        except Exception:
            self.logger.warning("Unable to resolve catalog names", exc_info=True)
        try:
            return self.names.render(result)
        except Exception:
            self.logger.warning("Unable to format catalog result", exc_info=True)
            return result

    async def prepare(self, result: Any, artist_id: str | None = None) -> None:
        tracks = {}
        albums = {}
        artists = {}
        album_refs = {}
        for item in self.names.media(result):
            identity = media_key(item)
            if isinstance(item, Track) and item.album:
                if (
                    isinstance(item.album, Album)
                    and apple_item(item.album, Album)
                    and self.names.needs_lookup(item.album)
                ):
                    albums[item.album.item_id] = item.album
                elif (
                    (ref := album_key(item))
                    and ref[0] == APPLE
                    and not self.names.known(ref)
                    and not has_cjk(item.album.name)
                    and (one_id(item, ExternalID.ISRC) or "").startswith("JP")
                ):
                    album_refs[ref[2]] = item.album
            if not self.names.needs_lookup(item):
                continue
            if isinstance(item, Track):
                tracks[item.item_id] = item
            elif isinstance(item, Album):
                albums[item.item_id] = item
            elif item.media_type == MediaType.ARTIST:
                artists[item.item_id] = item
            elif item.media_type == MediaType.ALBUM:
                album_refs[item.item_id] = item
            elif item.media_type == MediaType.TRACK and not has_cjk(item.name):
                # Play history often contains just an Apple ID. Use only data already
                # cached by MA instead of issuing a separate Apple request per entry.
                provider = self.mass.get_provider(item.provider)
                if provider and provider.domain == APPLE:
                    cached = await self.mass.cache.get(
                        key=f"get_track.{item.item_id}",
                        provider=provider.instance_id,
                        base_class=Track,
                    )
                    if cached and media_key(cached) == identity:
                        tracks[item.item_id] = cached

        if not (tracks or albums or artists or album_refs):
            return
        album_links = AlbumLinks(self.client, sorted(album_refs))
        if tracks:
            rows = list(tracks.values())
            self._remember_rows(
                rows, await display_tracks(self.mass, self.client, rows, album_links)
            )
        if albums:
            rows = list(albums.values())
            self._remember_rows(rows, await self.decorate(rows, artist_id))
        if artists:
            await self._artist_names(artists)
        if album_refs:
            await self._album_names(
                {k: v for k, v in album_refs.items() if k not in albums}, album_links
            )

    def _remember_rows(self, rows: list, shown: list) -> None:
        for original, display in zip(rows, shown, strict=True):
            credits = {
                a.uri: b.name if a.name != b.name else None
                for a, b in zip(original.artists, display.artists, strict=True)
                if a.uri and a.uri == b.uri
            }
            self.names.remember(media_key(original), display.name, credits)

    async def _artist_names(self, artists: dict[str, Artist | ItemMapping]) -> None:
        for ids in batched(sorted(artists), 10, strict=False):
            links = await apple_relations(self.client, ids, "artist") or {}
            for identifier in ids:
                candidates = links.get(identifier, {})
                name = None
                if len(candidates) == 1:
                    info = next(iter(candidates.values()))
                    artist = artists[identifier]
                    if not artist.mbid or artist.mbid == info["id"]:
                        name = japanese_name(info["name"], info.get("country") == "JP")
                self.names.remember((APPLE, MediaType.ARTIST, identifier), name)

    async def _album_names(self, albums: dict[str, ItemMapping], album_links: AlbumLinks) -> None:
        # Compact mappings lack barcodes. Batch their exact Apple album links and
        # verify the official release in the barcode results before using its name.
        for ids in batched(sorted(albums), 10, strict=False):
            links = await album_links.get(ids) or {}
            releases = {k: next(iter(v.values())) for k, v in links.items() if len(v) == 1}
            codes = sorted(
                {
                    r["barcode"]
                    for r in releases.values()
                    if r.get("barcode") and is_valid_barcode(r["barcode"])
                }
            )
            hits = await lookup_releases(self.client, tuple(codes), compact=True) if codes else {}
            official = {
                r["id"]: r
                for group in hits.values()
                for r in group
                if r.get("status") == "Official" and r.get("id")
            }
            for identifier in ids:
                item = albums[identifier]
                info = releases.get(identifier, {})
                release = official.get(info.get("id"))
                name = None
                if release and (not item.mbid or item.mbid == release["id"]):
                    language = (release.get("text-representation") or {}).get("language")
                    name = japanese_name(release.get("title", ""), language == "jpn")
                self.names.remember((APPLE, MediaType.ALBUM, identifier), name)

    async def _editions(self, albums: list[Album], resolved: dict[str, list[Release]]) -> None:
        codes = {a.item_id: one_id(a, ExternalID.BARCODE) for a in albums}
        valid = sorted({code for code in codes.values() if code and is_valid_barcode(code)})
        hits: dict[str, list[Release]] = {}
        for batch in batched(valid, 32, strict=False):
            hits.update(await lookup_releases(self.client, batch, compact=True))
            for key, code in codes.items():
                if code in batch and (editions := official_editions(hits.get(code, []))):
                    resolved[key] = editions

        # A digital edition may use a different barcode. Require one active
        # MusicBrainz relation to the exact numeric Apple album ID.
        for ids in batched(sorted(codes.keys() - resolved.keys()), 10, strict=False):
            links = await apple_relations(self.client, ids, "album") or {}
            for key, candidates in links.items():
                if len(candidates) != 1:
                    continue
                rid, linked = next(iter(candidates.items()))
                exact = [r for r in hits.get(codes[key], []) if r.get("id") == rid]
                if not exact and has_cjk(linked["title"]):
                    record = await self.client.get_data(
                        f"release/{rid}?inc=release-groups+artist-credits"
                    )
                    if record and record.get("id") == rid:
                        exact = [record]
                if editions := official_editions(exact):
                    resolved[key] = editions

    async def decorate(self, rows: list[Album], artist_id: str | None) -> list[Album]:
        items = [a for a in rows if apple_item(a, Album)]
        if not artist_id and len(items) == 1 and len(items[0].artists) == 1:
            artist_id = items[0].artists[0].item_id
        artist_id = artist_id if artist_id and artist_id.isdecimal() else None
        library_titles: dict[str, str] = {}
        mbid = artist_name = original = None
        if artist_id:
            artists = self.mass.music.artists
            artist = await artists.get_library_item_by_prov_id(artist_id, "apple_music")
            if artist:
                mbid, original = artist.mbid, artist.sort_name
                if has_cjk(artist.name):
                    artist_name = artist.name
                for local in await artists.get_library_artist_albums(artist.item_id):
                    if has_cjk(local.name):
                        for mapping in local.provider_mappings:
                            if mapping.provider_domain == "apple_music":
                                library_titles[mapping.item_id] = local.name

        resolved: dict[str, list[Release]] = {}
        try:
            # Allow one full ten-second MusicBrainz throttle window during a library scan.
            async with asyncio.timeout(13):
                if artist_id and not artist_name:
                    links = await apple_relations(self.client, (artist_id,), "artist") or {}
                    candidates = links.get(artist_id, {})
                    if len(candidates) == 1:
                        info = next(iter(candidates.values()))
                        if not mbid or mbid == info["id"]:
                            mbid = info["id"]
                            artist_name = japanese_name(info["name"], info.get("country") == "JP")
                pending = [
                    a
                    for a in items
                    if (a.item_id not in library_titles and not has_cjk(a.name))
                    or (
                        artist_name
                        and len(a.artists) == 1
                        and not has_cjk(a.artists[0].name)
                        and a.artists[0].name != original
                    )
                ]
                await self._editions(pending, resolved)
        except LOOKUP_ERRORS as error:
            self.logger.debug("Partial MusicBrainz discography lookup: %s", error)

        # Apple often supplies the artist as a text-only ItemMapping. Learn its
        # spelling from an exact solo credit, never from a guest appearance.
        aliases = {original} if original else set()
        for album in items:
            if len(album.artists) != 1 or not (data := resolved.get(album.item_id)):
                continue
            credits = data[0]["artist-credit"]
            if len(credits) == 1 and credits[0]["artist"]["id"] == mbid:
                credit = album.artists[0]
                if credit.item_id == credit.name or credit.item_id == artist_id:
                    aliases.add(credit.name)

        output = []
        for album in rows:
            if not apple_item(album, Album):
                output.append(album)
                continue
            editions = resolved.get(album.item_id, [])
            credits = editions[0]["artist-credit"] if editions else []
            solo = len(album.artists) == 1
            if credits and (len(credits) != 1 or (mbid and credits[0]["artist"]["id"] != mbid)):
                solo = False
            show_artist = bool(
                solo
                and artist_name
                and (
                    album.artists[0].item_id == artist_id
                    or (
                        album.artists[0].item_id == album.artists[0].name
                        and album.artists[0].name in aliases
                    )
                    or (
                        album.artists[0].item_id == album.artists[0].name
                        and credits
                        and credits[0]["artist"]["name"] == artist_name
                    )
                )
            )
            name = library_titles.get(album.item_id) or catalog_title(album, editions, show_artist)
            display_artists = album.artists
            if show_artist and not has_cjk(display_artists[0].name):
                display_artists = UniqueList([replace(display_artists[0], name=artist_name)])
            elif solo and credits and not artist_id:
                # A mixed recommendation row has no parent artist. An exact release
                # with one matching credited name can identify a text-only artist.
                source = credits[0]["artist"]
                artist = album.artists[0]
                aliases_mb = {credits[0].get("name"), source.get("sort-name")}
                original_name = japanese_name(
                    source.get("name") or "", source.get("country") == "JP"
                )
                if (
                    original_name
                    and artist.name in aliases_mb
                    and artist.item_id == artist.name
                    and not has_cjk(artist.name)
                    and (not artist.mbid or artist.mbid == source["id"])
                ):
                    display_artists = UniqueList([replace(artist, name=original_name)])
            output.append(replace(album, name=name, artists=display_artists))
        return output
