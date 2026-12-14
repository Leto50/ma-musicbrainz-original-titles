"""Display copies for Apple Music album and track commands."""

from __future__ import annotations

import asyncio
import re
from dataclasses import replace
from functools import wraps
from itertools import batched
from typing import TYPE_CHECKING, Any

from music_assistant.helpers.external_ids import is_valid_barcode
from music_assistant_models.enums import ExternalID
from music_assistant_models.media_items import Album, UniqueList

from .lookups import LOOKUP_ERRORS, Release, apple_item, apple_relations, lookup_releases, one_id
from .matching import album_title, has_cjk, japanese_name
from .tracks import display_tracks

if TYPE_CHECKING:
    import logging

    from music_assistant.helpers.api import APICommandHandler
    from music_assistant.mass import MusicAssistant
    from music_assistant.providers.musicbrainz.api_client import MusicBrainzAPIClient

LIST = "music/artists/artist_albums"
DETAIL = ("music/albums/get_album", "music/albums/get")
TRACK_LISTS = (
    "music/albums/album_tracks",
    "music/artists/artist_tracks",
    "music/artists/top_tracks",
)
TRACK_DETAILS = ("music/tracks/get_track", "music/tracks/get")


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
    """Decorate outgoing album and track results. Leave provider and library objects untouched."""

    def __init__(
        self, mass: MusicAssistant, client: MusicBrainzAPIClient, logger: logging.Logger
    ) -> None:
        self.mass = mass
        self.client = client
        self.logger = logger
        self._installed: dict[str, tuple[APICommandHandler, APICommandHandler]] = {}

    def install(self) -> None:
        # MA 2.10 has no provider hook for outgoing results. Retain the command's
        # own argument parsing, scopes, authentication and alias metadata.
        for key in (LIST, *DETAIL, *TRACK_LISTS, *TRACK_DETAILS):
            if key in self._installed or not (original := self.mass.command_handlers.get(key)):
                continue
            wrapped = replace(original, target=self._wrap(original))
            self._installed[key] = (original, wrapped)
            self.mass.command_handlers[key] = wrapped
        if LIST in self._installed:
            self.logger.info(
                "Apple Music catalog display active for %d commands", len(self._installed)
            )
        else:
            self.logger.warning("Artist album list command unavailable on this server version")

    def uninstall(self) -> None:
        for key, (original, wrapped) in self._installed.items():
            if self.mass.command_handlers.get(key) is wrapped:
                self.mass.command_handlers[key] = original
        self._installed.clear()

    def _wrap(self, handler: APICommandHandler):
        @wraps(handler.target)
        async def display(*args: Any, **kwargs: Any) -> Any:
            result = await handler.target(*args, **kwargs)
            try:
                listing = handler.command == LIST or handler.command in TRACK_LISTS
                rows = result if listing else [result]
                if not rows:
                    return result
                if handler.command in TRACK_LISTS or handler.command in TRACK_DETAILS:
                    shown = await display_tracks(self.mass, self.client, rows)
                else:
                    if not any(apple_item(item, Album) for item in rows):
                        return result
                    params = handler.signature.bind(*args, **kwargs).arguments
                    artist_id = params.get("item_id") if listing else None
                    shown = await self.decorate(rows, artist_id)
                return shown if listing else shown[0]
            except Exception:
                # A metadata or compatibility failure must not break the original page.
                self.logger.warning("Unable to localize %s", handler.command, exc_info=True)
                return result

        return display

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
            output.append(replace(album, name=name, artists=display_artists))
        return output
