"""Format copies of Music Assistant results and events from verified display names."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, replace
from itertools import batched
from time import monotonic
from typing import TYPE_CHECKING, Any

from music_assistant_models.enums import ExternalID, MediaType
from music_assistant_models.media_items import (
    Album,
    Artist,
    ItemMapping,
    MediaCollection,
    Playlist,
    RecommendationFolder,
    SearchResults,
    Track,
)
from music_assistant_models.player import Player
from music_assistant_models.player_queue import PlayerQueue
from music_assistant_models.queue_item import QueueItem

from .changes import KINDS, Changes
from .lookups import apple_item, one_id
from .matching import has_cjk
from .tracks import album_from_url, linked_album

if TYPE_CHECKING:
    from music_assistant.mass import MusicAssistant

type Key = tuple[str, MediaType, str]
type Pending = dict[Key, Track | Artist | Album | ItemMapping]

APPLE = "apple_music"
LIBRARY = "library"


def media_key(item: Any) -> Key | None:
    if not isinstance(item, (Artist, Album, Track, ItemMapping)):
        return None
    if item.media_type not in KINDS or not item.item_id.isdecimal():
        return None
    if item.provider == LIBRARY:
        return LIBRARY, item.media_type, item.item_id
    if isinstance(item, ItemMapping):
        if item.provider.partition("--")[0] != APPLE:
            return None
    elif not apple_item(item, type(item)):
        return None
    return APPLE, item.media_type, item.item_id


def station_artist(item: Any) -> ItemMapping | None:
    """Identify an Apple artist station, keeping the localized station suffix."""
    if (
        not isinstance(item, (Playlist, ItemMapping))
        or item.media_type != MediaType.PLAYLIST
        or item.provider.partition("--")[0] != APPLE
        or not item.item_id.startswith("ra.")
        or not item.item_id[3:].isdecimal()
    ):
        return None
    if isinstance(item, Playlist) and (
        item.is_editable
        or not item.is_dynamic
        or {(m.provider_domain, m.item_id) for m in item.provider_mappings}
        != {(APPLE, item.item_id)}
    ):
        return None
    # Apple can also seed a radio from a song ID. Only accept artist station labels.
    for suffix in (" et autres artistes", " & More", " and More"):
        if item.name.endswith(suffix) and len(item.name) > len(suffix):
            return ItemMapping(
                media_type=MediaType.ARTIST,
                item_id=item.item_id[3:],
                provider=item.provider,
                name=item.name[: -len(suffix)],
            )
    return None


def album_key(track: Track) -> Key | None:
    """A text-only album mapping still has an ID in the Apple track URL."""
    if result := media_key(track.album):
        return result
    album = track.album
    if (
        isinstance(album, ItemMapping)
        and album.provider.partition("--")[0] == APPLE
        and album.item_id == album.name
        and (album_id := linked_album(track))
    ):
        return APPLE, MediaType.ALBUM, album_id
    return None


@dataclass(frozen=True)
class Label:
    expires: float
    title: str | None
    credits: dict[str, tuple[float, str | None]]
    compact: bool


class DisplayNames:
    """Keep only titles and exact credits. Never cache user objects or playback state."""

    def __init__(self, mass: MusicAssistant) -> None:
        self.mass = mass
        self.library: dict[Key, str] = {}
        self.saved: dict[Key, list[Key]] = {}
        self._links: dict[Key, list[Key]] = {}
        self._aliases: dict[Key, Key] = {}
        self.revision = 0
        self.index_ready = False
        self._queued: dict[tuple[str, str], QueueItem | None] = {}
        self.catalog: OrderedDict[Key, Label] = OrderedDict()

    async def refresh_library(self, changes: Changes | None = None) -> None:
        """Read only changed library mappings and publish the new labels without yielding."""
        db = self.mass.music.database
        rows = []
        references: dict[str, set[str | None]] = {}
        for kind in KINDS:
            batches = batched(changes[kind], 400, strict=False) if changes is not None else ((),)
            for ids in batches:
                params = {"kind": kind.value}
                if ids:
                    params["ids"] = ids
                result = await db.get_rows_from_query(
                    f"SELECT m.item_id, m.provider_item_id, i.name FROM {kind.value}s i "
                    "JOIN provider_mappings m ON m.item_id=i.item_id AND m.media_type=:kind "
                    "WHERE m.provider_domain='apple_music' AND NOT EXISTS ("
                    "SELECT 1 FROM provider_mappings p WHERE p.item_id=m.item_id "
                    "AND p.media_type=m.media_type AND p.provider_domain!='apple_music')"
                    + (" AND m.item_id IN :ids" if ids else ""),
                    params,
                    limit=0,
                )
                rows.extend((kind, row) for row in result)
        # A text-only library album can point at a numeric edition through its
        # tracks. Keep the link so later edition renames and deletions propagate.
        batches = (
            batched(changes[MediaType.ALBUM], 400, strict=False) if changes is not None else ((),)
        )
        for ids in batches:
            for row in await db.get_rows_from_query(
                "SELECT a.item_id, t.provider_item_id, t.url FROM provider_mappings a "
                "JOIN album_tracks x ON x.album_id=a.item_id "
                "JOIN provider_mappings t ON t.item_id=x.track_id AND t.media_type='track' "
                "WHERE a.media_type='album' AND a.provider_domain='apple_music' "
                "AND a.provider_item_id GLOB '*[^0-9]*' AND t.provider_domain='apple_music' "
                "AND NOT EXISTS (SELECT 1 FROM provider_mappings p WHERE p.item_id=a.item_id "
                "AND p.media_type='album' AND p.provider_domain!='apple_music')"
                + (" AND a.item_id IN :ids" if ids else ""),
                {"ids": ids} if ids else {},
                limit=0,
            ):
                references.setdefault(str(row["item_id"]), set()).add(
                    album_from_url(row["url"], row["provider_item_id"])
                )

        self.index_ready = True
        self.revision += 1
        affected = set()
        if changes is None:
            for key in self.saved:
                self.catalog.pop(key, None)
            self.saved.clear()
            self.library.clear()
            self._links.clear()
            self._aliases.clear()
        else:
            for kind, ids in changes.items():
                for identifier in ids:
                    local = (LIBRARY, kind, str(identifier))
                    self.library.pop(local, None)
                    self._aliases.pop(local, None)
                    for key in self._links.pop(local, ()):
                        self.saved[key].remove(local)
                        affected.add(key)
        for kind, row in rows:
            local = (LIBRARY, kind, str(row["item_id"]))
            key = (APPLE, kind, row["provider_item_id"])
            self._links.setdefault(local, []).append(key)
            self.saved.setdefault(key, []).append(local)
            affected.add(key)
            if has_cjk(row["name"]):
                self.library[local] = row["name"]
        for key in affected:
            owners = self.saved[key]
            if not owners:
                del self.saved[key]
            titles = {self.library[k] for k in owners if k in self.library}
            title = titles.pop() if len(titles) == 1 else None
            if not owners or self.library.get(key) != title:
                self.catalog.pop(key, None)
            if title:
                self.library[key] = title
            else:
                self.library.pop(key, None)
        for identifier, links in references.items():
            if len(links) == 1 and None not in links:
                self._aliases[LIBRARY, MediaType.ALBUM, identifier] = (
                    APPLE,
                    MediaType.ALBUM,
                    links.pop(),
                )

    def remember(
        self,
        identity: Key,
        name: str | None,
        credits: dict[str, str | None] | None = None,
        *,
        verified: bool = True,
        compact: bool = False,
    ) -> None:
        """Expire each field independently. Never promote a failure to a negative hit."""
        if identity[0] != APPLE:
            return
        now = monotonic()
        old = self._entry(identity)
        title = old.title if old and old.expires > now else None
        expires = old.expires if old else 0
        labels = dict(old.credits) if old else {}
        if name and has_cjk(name):
            # A lookup for a missing credit starts from the known title. Getting that
            # title back confirms nothing, so it still has to expire.
            if name != title:
                self.revision += 1
                title, expires = name, now + 3600
        elif not title and verified:
            expires = now + (30 if compact else 600)
        elif old:
            compact = old.compact
        for uri, value in (credits or {}).items():
            if value:
                if labels.get(uri, (0, None))[1] != value:
                    self.revision += 1
                labels[uri] = now + 3600, value
            elif verified and uri not in labels:
                labels[uri] = now + 600, None
        if expires <= now and not labels:
            return
        self.catalog[identity] = Label(expires, title, labels, compact)
        self.catalog.move_to_end(identity)
        if len(self.catalog) > 8192:
            self.catalog.popitem(last=False)

    def _entry(self, identity: Key) -> Label | None:
        if (entry := self.catalog.get(identity)) is None:
            return None
        now = monotonic()
        if any(end <= now for end, _ in entry.credits.values()):
            entry = replace(
                entry, credits={k: v for k, v in entry.credits.items() if v[0] > now}
            )
            self.catalog[identity] = entry
        if entry.expires <= now and not entry.credits:
            del self.catalog[identity]
            return None
        self.catalog.move_to_end(identity)
        return entry

    def known(self, identity: Key | None, *, full: bool = False) -> bool:
        if not identity:
            return False
        if identity in self.library:
            return True
        entry = self._entry(identity)
        return bool(
            entry and entry.expires > monotonic()
            and (entry.title or not full or not entry.compact)
        )

    def name(self, identity: Key | None, original: str) -> str:
        if not identity or has_cjk(original):
            return original
        if identity in self.library:
            return self.library[identity]
        if identity[0] == LIBRARY and (alias := self._aliases.get(identity)):
            return self.library.get(alias, original)
        if (entry := self._entry(identity)) and entry.expires > monotonic():
            return entry.title or original
        return original

    def _localized(self, track: Track) -> bool:
        return media_key(track) in self.library or any(
            media_key(a) in self.library for a in track.artists
        )

    def player_item(self, player: Player) -> QueueItem | None:
        media = player.current_media
        if media and media.source_id and media.queue_item_id:
            # Several clients consume one broadcast synchronously. Discard this
            # index at the next event-loop turn, before later queue changes.
            key = (media.source_id, media.queue_item_id)
            if key not in self._queued:
                if not self._queued:
                    asyncio.get_running_loop().call_soon(self._queued.clear)
                self._queued[key] = self.mass.player_queues.get_item(*key)
            return self._queued[key]
        return None

    def render(self, item: Any, pending: Pending | None = None) -> Any:
        """Apply known labels and collect only missing identities in the same pass."""
        if isinstance(item, (list, tuple)):
            values = []
            changed = False
            for child in item:
                shown = self.render(child, pending)
                values.append(shown)
                changed |= shown is not child
            return type(item)(values) if changed else item
        if type(item) is dict:
            changes = {}
            for key, child in item.items():
                if (shown := self.render(child, pending)) is not child:
                    changes[key] = shown
            return item | changes if changes else item
        if isinstance(item, (RecommendationFolder, MediaCollection)):
            return self._children(item, pending, "items")
        if isinstance(item, SearchResults):
            return self._children(item, None, "artists", "albums", "tracks", "playlists")
        if isinstance(item, PlayerQueue):
            return self._children(item, pending, "current_item", "next_item", "sources")
        if isinstance(item, QueueItem):
            track = item.media_item
            if not isinstance(track, Track) or media_key(track) is None:
                return item
            shown = self.render(track, pending)
            if shown is track and not self._localized(track):
                return item
            label = f"{shown.artist_str} - {shown.name}" if shown.artists else shown.name
            if shown.version:
                label += f" ({shown.version})"
            if shown is track and label == item.name:
                return item
            return replace(item, name=label, media_item=shown)
        if isinstance(item, Player):
            queued = self.player_item(item)
            if (
                not queued
                or not isinstance(queued.media_item, Track)
                or media_key(queued.media_item) is None
            ):
                return item
            display_queue_item = self.render(queued, pending)
            shown = display_queue_item.media_item
            if display_queue_item is queued and not self._localized(shown):
                return item
            media = item.current_media
            original = queued.media_item
            title = shown.name
            if original.version and media.title == f"{original.name} ({original.version})":
                title += f" ({original.version})"
            album_artist = media.album_artist
            if album_artist and album_artist == original.artist_str:
                album_artist = shown.artist_str
            return replace(
                item,
                current_media=replace(
                    media,
                    title=title,
                    album_artist=album_artist,
                    artist=shown.artist_str,
                    album=shown.album.name if shown.album else media.album,
                ),
            )
        if artist := station_artist(item):
            key = media_key(artist)
            if pending is not None and key and not has_cjk(artist.name) and not self.known(key):
                pending.setdefault(key, artist)
            name = self.name(key, artist.name)
            if name != artist.name:
                return replace(item, name=name + item.name[len(artist.name) :])
            return item
        if not (identity := media_key(item)):
            return item
        if identity[0] != APPLE:
            pending = None
        name = self.name(identity, item.name)
        changes = {}
        if name != item.name:
            changes["name"] = name
        missing = (
            pending is not None
            and not has_cjk(name)
            and not self.known(identity, full=not isinstance(item, ItemMapping))
        )
        if isinstance(item, (Track, Album)):
            entry = self._entry(identity)
            credits = entry.credits if entry else {}
            artists = None
            for index, artist in enumerate(item.artists):
                if has_cjk(artist.name):
                    continue
                key = media_key(artist)
                label = self.name(key, artist.name)
                if label == artist.name:
                    if artist.uri in credits:
                        label = credits[artist.uri][1] or artist.name
                    elif pending is not None and not missing and not self.known(key):
                        # A compact result may have supplied only a title.
                        missing = True
                if label != artist.name:
                    if artists is None:
                        artists = list(item.artists)
                    artists[index] = replace(artist, name=label)
            if artists is not None:
                changes["artists"] = type(item.artists)(artists)
        if missing and pending is not None:
            # Prefer full media when both a compact and a full row are present.
            if isinstance(item, ItemMapping):
                pending.setdefault(identity, item)
            else:
                # Supply already known track fields to the resolver as well.
                # Album matching still needs the provider's original credits.
                pending[identity] = (
                    replace(item, **changes) if changes and isinstance(item, Track) else item
                )
        if isinstance(item, Track) and item.album:
            album = item.album
            if isinstance(album, Album):
                album = self.render(album, pending)
            elif not has_cjk(album.name):
                ref = album_key(item) if identity[0] == APPLE else media_key(album)
                title = self.name(ref, album.name)
                if title != album.name:
                    album = replace(album, name=title)
                elif (
                    pending is not None
                    and ref
                    and ref[0] == APPLE
                    and not self.known(ref)
                    and (one_id(item, ExternalID.ISRC) or "").startswith("JP")
                ):
                    pending.setdefault(ref, album)
            if album is not item.album:
                changes["album"] = album
        return replace(item, **changes) if changes else item

    def _children(self, item: Any, pending: Pending | None, *fields: str) -> Any:
        changes = {}
        for field in fields:
            original = getattr(item, field)
            if (value := self.render(original, pending)) is not original:
                changes[field] = value
        return replace(item, **changes) if changes else item
