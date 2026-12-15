"""Display original Japanese names for Apple Music library items in Music Assistant."""

from __future__ import annotations

import asyncio
import sqlite3
from collections import defaultdict
from contextlib import suppress
from itertools import batched
from time import monotonic
from typing import TYPE_CHECKING

from music_assistant.helpers.external_ids import is_valid_barcode
from music_assistant.models.plugin import PluginProvider
from music_assistant.providers.musicbrainz.api_client import MusicBrainzAPIClient
from music_assistant.providers.musicbrainz.provider import MusicbrainzProvider
from music_assistant_models.enums import EventType, ExternalID, MediaType
from music_assistant_models.errors import MediaNotFoundError
from music_assistant_models.media_items import Album, Artist, Track

from .catalog import CatalogDisplay
from .changes import Changes, LibraryChanges, evidence
from .lookups import LOOKUP_ERRORS, Item, apple_relations, lookup_releases, one_id
from .matching import (
    album_title,
    has_cjk,
    japanese_name,
    matching_recordings,
    recording_at_position,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from music_assistant.mass import MusicAssistant
    from music_assistant_models.config_entries import ProviderConfig
    from music_assistant_models.event import MassEvent
    from music_assistant_models.provider import ProviderManifest


async def setup(
    mass: MusicAssistant, manifest: ProviderManifest, config: ProviderConfig
) -> MusicBrainzOriginalTitles:
    return MusicBrainzOriginalTitles(mass, manifest, config, set())


def eligible(item: Item) -> bool:
    return (
        item.provider == "library"
        and not has_cjk(item.name)
        and {m.provider_domain for m in item.provider_mappings} == {"apple_music"}
    )


def apple_id(artist: Artist) -> str | None:
    ids = {m.item_id for m in artist.provider_mappings if m.item_id.isdecimal()}
    return ids.pop() if len(ids) == 1 else None


class MusicBrainzOriginalTitles(PluginProvider):
    """Update display names after imports, including forced library refreshes."""

    _unsubscribe: Callable[[], None] | None = None
    _task: asyncio.Task[None] | None = None
    _requested = False
    _journal: LibraryChanges | None = None
    _next_full: float = 0
    _catalog: CatalogDisplay | None = None

    async def loaded_in_mass(self) -> None:
        # Use the same client, MusicBrainz cache and throttle as the built-in provider.
        self.client = MusicBrainzAPIClient(self.mass)
        self._catalog = CatalogDisplay(self.mass, self.client, self.logger)
        self._catalog.install()
        self._unsubscribe = self.mass.subscribe(
            self._schedule,
            (
                EventType.MUSIC_SYNC_COMPLETED,
                EventType.MEDIA_ITEM_ADDED,
                EventType.MEDIA_ITEM_UPDATED,
                EventType.MEDIA_ITEM_DELETED,
            ),
        )
        self._schedule()

    async def unload(self, is_removed: bool = False) -> None:
        if self._catalog:
            self._catalog.uninstall()
            self._catalog = None
        if self._unsubscribe:
            self._unsubscribe()
            self._unsubscribe = None
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        if self._journal:
            # The server may already have closed the connection during shutdown.
            with suppress(sqlite3.Error, ValueError):
                await self._journal.close()
            self._journal = None
        await super().unload(is_removed)

    def _schedule(self, event: MassEvent | None = None) -> None:
        if not self._unsubscribe:
            return
        if event and event.event != EventType.MUSIC_SYNC_COMPLETED:
            # Removals and mixed-provider changes can invalidate existing names.
            if (
                not isinstance(event.data, (Artist, Album, Track))
                or event.data.provider != "library"
            ):
                return
        self._requested = True
        if self._task is None or self._task.done():
            self._task = self.mass.create_task(self._run(), eager_start=False)

    async def _run(self) -> None:
        # MA can unload this instance while its MusicBrainz dependency starts.
        # Keep all initial database I/O in the task cancelled by unload().
        if self._catalog and self._journal is None:
            self._journal = LibraryChanges(self.mass.music.database)
            try:
                await self._journal.install()
            except sqlite3.Error:
                self.logger.warning("Change tracking unavailable, using full scans", exc_info=True)
                await self._journal.close()
                self._journal = None
            await self._catalog.names.refresh_library()
        while self._requested:
            await asyncio.sleep(2)  # coalesce related adds and metadata updates
            self._requested = False
            provider = self.mass.get_provider("musicbrainz")
            if not isinstance(provider, MusicbrainzProvider):
                return
            try:
                await self._sync(provider)
            except (*LOOKUP_ERRORS, sqlite3.Error) as error:
                self._next_full = 0
                self.logger.warning("Display scan interrupted: %s", error)

    async def _sync(self, provider: MusicbrainzProvider) -> None:
        changes = None
        if self._journal and self._catalog:
            try:
                changes = await self._journal.take(self._catalog.names.library)
            except sqlite3.Error:
                self.logger.warning(
                    "Change tracking interrupted, reconciling library", exc_info=True
                )
                await self._journal.close()
                self._journal = None
        # Reconcile on startup and on the first batch after a day, including
        # updates from other connections and previously unavailable metadata.
        if monotonic() >= self._next_full:
            changes = None
        elif changes is not None and not any(changes.values()):
            return
        # If processing fails after consuming a batch, reconcile on the next event.
        deadline = self._next_full
        self._next_full = 0
        await self._scan(provider, changes)
        if self._catalog:
            await self._catalog.names.refresh_library(changes)
        self._next_full = monotonic() + 86400 if changes is None else deadline

    async def _items(self, kind: MediaType, changes: Changes | None):
        controller = self.mass.music.get_controller(kind)
        if changes is None:
            async for item in controller.iter_library_items(
                order_by="timestamp_added" if kind == MediaType.TRACK else "sort_name",
                library_items_only=False,
            ):
                yield item
            return
        for ids in batched(changes[kind], 400, strict=False):
            for item in await controller.get_library_items_by_query(
                extra_query_parts=[f"{controller.db_table}.item_id IN :changed_ids"],
                extra_query_params={"changed_ids": ids},
                in_library_only=False,
                limit=0,
            ):
                yield item

    async def _scan(self, provider: MusicbrainzProvider, changes: Changes | None = None) -> None:
        artists = [
            artist async for artist in self._items(MediaType.ARTIST, changes) if eligible(artist)
        ]
        names, unresolved = await self._artist_names(artists)
        # Keep a bounded sample only for artists with no direct identity.
        references: dict[str, dict[str, int]] = defaultdict(dict)
        jp_albums: set[str] = set()
        tracks_changed = artists_changed = 0
        if changes is not None:
            # A second solo recording can unlock an artist even if the first
            # track was added in an earlier sync.
            db = self.mass.music.database
            async for identifier, code, duration in evidence(
                db, MediaType.ARTIST, {int(key) for key in unresolved}
            ):
                if len(references[identifier]) < 2:
                    references[identifier][code] = duration
        async for track in self._items(MediaType.TRACK, changes):
            if not track.duration or {m.provider_domain for m in track.provider_mappings} != {
                "apple_music"
            }:
                continue
            if not (code := one_id(track, ExternalID.ISRC)):
                continue
            if changes is None and code.startswith("JP"):
                if track.album:
                    jp_albums.add(track.album.item_id)
                if len(track.artists) == 1 and track.artists[0].item_id in unresolved:
                    sample = references[track.artists[0].item_id]
                    if len(sample) < 2:
                        sample[code] = track.duration
            if not eligible(track):
                continue
            try:
                name = await self._track_name(provider, track, code)
            except LOOKUP_ERRORS as error:
                self.logger.debug("Track lookup skipped: %s", error)
                continue
            if name:
                tracks_changed += await self._display(track, name)

        for artist in artists:
            name = names.get(artist.item_id)
            if not name and len(sample := references.get(artist.item_id, {})) == 2:
                try:
                    name = await self._artist_from_tracks(provider, artist, sample)
                except LOOKUP_ERRORS as error:
                    self.logger.debug("Artist credit lookup skipped: %s", error)
            if name:
                artists_changed += await self._display(artist, name)

        albums_changed = await self._albums(jp_albums, changes)
        self.logger.info(
            "Display scan finished (%s): %d artists, %d albums, %d tracks renamed",
            "full" if changes is None else "incremental",
            artists_changed,
            albums_changed,
            tracks_changed,
        )

    async def _artist_names(self, artists: list[Artist]) -> tuple[dict[str, str], set[str]]:
        names: dict[str, str] = {}
        unresolved: set[str] = set()
        by_apple: dict[str, list[Artist]] = defaultdict(list)
        for artist in artists:
            if artist.mbid:
                try:
                    details = await self.client.get_data(f"artist/{artist.mbid}")
                except LOOKUP_ERRORS as error:
                    self.logger.debug("Artist lookup skipped: %s", error)
                    continue
                if details and (
                    name := japanese_name(details["name"], details.get("country") == "JP")
                ):
                    names[artist.item_id] = name
            elif key := apple_id(artist):
                by_apple[key].append(artist)

        for batch in batched(sorted(by_apple), 6, strict=False):
            try:
                matches = await apple_relations(self.client, batch, "artist")
            except LOOKUP_ERRORS as error:
                self.logger.debug("Artist relations skipped: %s", error)
                continue
            if matches is None:
                continue
            for key in batch:
                if len(by_apple[key]) != 1:
                    continue
                artist = by_apple[key][0]
                candidates = matches.get(key, {})
                if not candidates:
                    unresolved.add(artist.item_id)
                elif len(candidates) == 1:
                    details = next(iter(candidates.values()))
                    if name := japanese_name(details["name"], details.get("country") == "JP"):
                        names[artist.item_id] = name
        return names, unresolved

    async def _artist_from_tracks(
        self, provider: MusicbrainzProvider, artist: Artist, sample: dict[str, int]
    ) -> str | None:
        """Require two distinct solo credits and an exact alias for the Apple artist."""
        recordings: set[str] = set()
        credits: set[str] = set()
        for code, duration in sample.items():
            hits = matching_recordings(duration, await provider.get_recordings_by_isrc(code))
            if len(hits) != 1:
                return None
            recording = await provider.get_recording_details(next(iter(hits)))
            if len(recording.artist_credit) != 1:
                return None
            recordings.add(recording.id)
            credits.add(recording.artist_credit[0].artist.id)
        if len(recordings) != 2 or len(credits) != 1:
            return None
        details = await provider.get_artist_details(credits.pop())
        if artist.name.casefold() not in {a.name.casefold() for a in details.aliases or []}:
            return None
        return japanese_name(details.name, True)

    async def _albums(self, jp_albums: set[str], changes: Changes | None) -> int:
        by_code: dict[str, list[Album]] = defaultdict(list)
        async for album in self._items(MediaType.ALBUM, changes):
            if (
                eligible(album)
                and (code := one_id(album, ExternalID.BARCODE))
                and is_valid_barcode(code)
            ):
                by_code[code].append(album)
        if changes is not None:
            candidates = {int(a.item_id) for group in by_code.values() for a in group}
            async for identifier, _, _ in evidence(
                self.mass.music.database, MediaType.ALBUM, candidates
            ):
                jp_albums.add(identifier)
        changed = 0
        for batch in batched(sorted(by_code), 5, strict=False):
            try:
                matches = await lookup_releases(self.client, batch)
            except LOOKUP_ERRORS as error:
                self.logger.debug("Album lookup skipped: %s", error)
                continue
            for code, releases in matches.items():
                for album in by_code[code]:
                    title = album_title(
                        album.name,
                        releases,
                        jp_recording=album.item_id in jp_albums,
                        release_id=album.mbid,
                        group_id=album.get_external_id(ExternalID.MB_RELEASEGROUP),
                    )
                    if title:
                        changed += await self._display(album, title)
        return changed

    async def _track_name(
        self, provider: MusicbrainzProvider, track: Track, code: str
    ) -> str | None:
        hits = matching_recordings(track.duration, await provider.get_recordings_by_isrc(code))
        if track.mbid:
            hits = {key: title for key, title in hits.items() if key == track.mbid}
        if len(hits) > 1 and track.album and track.disc_number and track.track_number:
            # A remaster can reuse the original ISRC. Require every matching edition
            # to agree on the recording at the local disc and track position.
            album = await self.mass.music.albums.get_library_item(track.album.item_id)
            if not (barcode := one_id(album, ExternalID.BARCODE)) or not is_valid_barcode(barcode):
                return None
            releases = (await lookup_releases(self.client, (barcode,))).get(barcode, [])
            if not 1 <= len(releases) <= 5:
                return None
            ids = set()
            for release in releases:
                if release.get("status") != "Official" or not release.get("id"):
                    return None
                data = await self.client.get_data(f"release/{release['id']}?inc=recordings+isrcs")
                recording = recording_at_position(
                    data or {}, track.disc_number, track.track_number, code
                )
                if recording not in hits:
                    return None
                ids.add(recording)
            hits = {key: title for key, title in hits.items() if key in ids}
        if len(hits) != 1:
            return None
        return japanese_name(next(iter(hits.values())), code.startswith("JP"))

    async def _display(self, item: Item, name: str) -> bool:
        """Change only the display name. Leave search keys, sort keys and mappings alone."""
        controller = self.mass.music.get_controller(item.media_type)
        with suppress(MediaNotFoundError):
            current = await controller.get_library_item(item.item_id)
            if (
                current.name != item.name
                or not eligible(current)
                or current.external_ids != item.external_ids
                or current.provider_mappings != item.provider_mappings
            ):
                return False
            # The normal overwrite path also replaces IDs, credits and provider data.
            await self.mass.music.database.execute_write(
                f"UPDATE {controller.db_table} SET name = :new WHERE item_id = :id AND name = :old",
                {"new": name, "id": int(item.item_id), "old": item.name},
            )
            updated = await controller.get_library_item(item.item_id)
            if updated.name == name:
                self.mass.signal_event(EventType.MEDIA_ITEM_UPDATED, updated.uri, updated)
                return True
        return False
