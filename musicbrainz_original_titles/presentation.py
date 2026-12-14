"""Format copies of Music Assistant results and events from verified display names."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from time import monotonic
from typing import TYPE_CHECKING, Any

from music_assistant_models.enums import MediaType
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

from .lookups import apple_item
from .matching import has_cjk
from .tracks import album_from_url, linked_album

if TYPE_CHECKING:
    from music_assistant.mass import MusicAssistant

type Key = tuple[str, MediaType, str]

APPLE = "apple_music"
LIBRARY = "library"
KINDS = (MediaType.ARTIST, MediaType.ALBUM, MediaType.TRACK)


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
    credits: dict[str, str | None]


class DisplayNames:
    """Keep only titles and exact credits. Never cache user objects or playback state."""

    def __init__(self, mass: MusicAssistant) -> None:
        self.mass = mass
        self.library: dict[Key, str] = {}
        self.saved: set[Key] = set()
        self.catalog: OrderedDict[Key, Label] = OrderedDict()

    async def refresh_library(self) -> None:
        # History and restored queues can contain a snapshot from before a rename.
        names = {}
        saved = set()
        for kind in KINDS:
            rows = await self.mass.music.database.get_rows_from_query(
                f"SELECT m.item_id, m.provider_item_id, i.name FROM {kind.value}s i "
                "JOIN provider_mappings m ON m.item_id=i.item_id AND m.media_type=:kind "
                "WHERE m.provider_domain='apple_music' AND NOT EXISTS ("
                "SELECT 1 FROM provider_mappings p WHERE p.item_id=m.item_id "
                "AND p.media_type=m.media_type AND p.provider_domain!='apple_music')",
                {"kind": kind.value},
                limit=0,
            )
            for row in rows:
                saved.add((APPLE, kind, row["provider_item_id"]))
                if has_cjk(row["name"]):
                    names[LIBRARY, kind, str(row["item_id"])] = row["name"]
                    names[APPLE, kind, row["provider_item_id"]] = row["name"]
        # A playlist import can leave a second, text-only library album alongside
        # the real Apple edition. Require every linked track URL to agree on its ID.
        references: dict[str, set[str | None]] = {}
        for row in await self.mass.music.database.get_rows_from_query(
            "SELECT a.item_id, t.provider_item_id, t.url FROM provider_mappings a "
            "JOIN album_tracks x ON x.album_id=a.item_id "
            "JOIN provider_mappings t ON t.item_id=x.track_id AND t.media_type='track' "
            "WHERE a.media_type='album' AND a.provider_domain='apple_music' "
            "AND a.provider_item_id GLOB '*[^0-9]*' AND t.provider_domain='apple_music' "
            "AND NOT EXISTS (SELECT 1 FROM provider_mappings p WHERE p.item_id=a.item_id "
            "AND p.media_type='album' AND p.provider_domain!='apple_music')",
            limit=0,
        ):
            references.setdefault(str(row["item_id"]), set()).add(
                album_from_url(row["url"], row["provider_item_id"])
            )
        for identifier, ids in references.items():
            if len(ids) == 1 and None not in ids:
                if title := names.get((APPLE, MediaType.ALBUM, ids.pop())):
                    names[LIBRARY, MediaType.ALBUM, identifier] = title
        self.library = names
        self.saved = saved

    def remember(
        self, identity: Key, name: str | None, credits: dict[str, str | None] | None = None
    ) -> None:
        if identity[0] != APPLE:
            return
        previous = self.catalog.get(identity)
        label = name if name and has_cjk(name) else None
        if previous:
            label = label or previous.title
            credits = previous.credits | (credits or {})
        self.catalog[identity] = Label(
            monotonic() + (3600 if label or any((credits or {}).values()) else 120),
            label,
            credits or {},
        )
        self.catalog.move_to_end(identity)
        if len(self.catalog) > 8192:
            self.catalog.popitem(last=False)

    def known(self, identity: Key | None) -> bool:
        if not identity:
            return False
        if (entry := self.catalog.get(identity)) and entry.expires <= monotonic():
            del self.catalog[identity]
        return identity in self.catalog or identity in self.saved or identity in self.library

    def needs_lookup(self, item: Any) -> bool:
        identity = media_key(item)
        if not self.known(identity):
            return True
        # A previous compact album or track response only supplied a title.
        # Resolve the full credits independently when a richer response arrives.
        if isinstance(item, (Track, Album)):
            credits = self.catalog[identity].credits if identity in self.catalog else {}
            return any(
                not has_cjk(a.name) and not self.known(media_key(a)) and a.uri not in credits
                for a in item.artists
            )
        return False

    def name(self, identity: Key | None, original: str) -> str:
        if not identity or has_cjk(original):
            return original
        if identity in self.library:
            return self.library[identity]
        if self.known(identity) and identity in self.catalog:
            return self.catalog[identity].title or original
        return original

    def _localized(self, track: Track) -> bool:
        return media_key(track) in self.library or any(
            media_key(a) in self.library for a in track.artists
        )

    def player_item(self, player: Player) -> QueueItem | None:
        media = player.current_media
        if media and media.source_id and media.queue_item_id:
            return self.mass.player_queues.get_item(media.source_id, media.queue_item_id)
        return None

    def media(self, item: Any):
        """Collect the displayable entities without traversing unrelated provider data."""
        if isinstance(item, (list, tuple)):
            for child in item:
                yield from self.media(child)
        elif type(item) is dict:
            for child in item.values():
                yield from self.media(child)
        elif isinstance(item, (RecommendationFolder, MediaCollection)):
            yield from self.media(item.items)
        elif isinstance(item, PlayerQueue):
            yield from self.media((item.current_item, item.next_item, item.sources))
        elif isinstance(item, QueueItem):
            yield from self.media(item.media_item)
        elif isinstance(item, Player):
            yield from self.media(self.player_item(item))
        elif artist := station_artist(item):
            yield artist
        elif (identity := media_key(item)) and identity[0] == APPLE:
            yield item

    def render(self, item: Any) -> Any:
        """Synchronous so events never have to wait for network I/O."""
        if isinstance(item, (list, tuple)):
            values = [self.render(child) for child in item]
            if all(a is b for a, b in zip(values, item, strict=True)):
                return item
            return type(item)(values)
        if type(item) is dict:
            changes = {}
            for key, child in item.items():
                if (shown := self.render(child)) is not child:
                    changes[key] = shown
            return item | changes if changes else item
        if isinstance(item, (RecommendationFolder, MediaCollection)):
            return self._children(item, "items")
        if isinstance(item, SearchResults):
            return self._children(item, "artists", "albums", "tracks", "playlists")
        if isinstance(item, PlayerQueue):
            return self._children(item, "current_item", "next_item", "sources")
        if isinstance(item, QueueItem):
            track = item.media_item
            if not isinstance(track, Track) or media_key(track) is None:
                return item
            shown = self.render(track)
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
            display_queue_item = self.render(queued)
            shown = display_queue_item.media_item
            if display_queue_item is queued and not self._localized(shown):
                return item
            media = item.current_media
            return replace(
                item,
                current_media=replace(
                    media,
                    title=shown.name,
                    artist=shown.artist_str,
                    album=shown.album.name if shown.album else media.album,
                ),
            )
        if artist := station_artist(item):
            name = self.name(media_key(artist), artist.name)
            if name != artist.name:
                return replace(item, name=name + item.name[len(artist.name) :])
            return item
        if not (identity := media_key(item)):
            return item
        name = self.name(identity, item.name)
        changes = {}
        if name != item.name:
            changes["name"] = name
        if isinstance(item, (Track, Album)):
            credits = self.catalog[identity].credits if identity in self.catalog else {}
            artists = []
            for artist in item.artists:
                shown = self.render(artist)
                if (
                    shown is artist
                    and not has_cjk(artist.name)
                    and (label := credits.get(artist.uri))
                ):
                    shown = replace(artist, name=label)
                artists.append(shown)
            if any(a is not b for a, b in zip(artists, item.artists, strict=True)):
                changes["artists"] = type(item.artists)(artists)
        if isinstance(item, Track) and item.album:
            album = self.render(item.album)
            if identity[0] == APPLE and album is item.album:
                title = self.name(album_key(item), album.name)
                if title != album.name:
                    album = replace(album, name=title)
            if album is not item.album:
                changes["album"] = album
        return replace(item, **changes) if changes else item

    def _children(self, item: Any, *fields: str) -> Any:
        changes = {}
        for field in fields:
            original = getattr(item, field)
            if (value := self.render(original)) is not original:
                changes[field] = value
        return replace(item, **changes) if changes else item
