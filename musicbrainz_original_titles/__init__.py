"""Display original Japanese names for Apple Music library items in Music Assistant."""

from __future__ import annotations

import asyncio
import sqlite3
from collections import defaultdict
from contextlib import nullcontext, suppress
from itertools import batched
from time import monotonic
from typing import TYPE_CHECKING, Any

from music_assistant.helpers import throttle_retry
from music_assistant.helpers.external_ids import is_valid_barcode, is_valid_isrc
from music_assistant.models.plugin import PluginProvider
from music_assistant.providers.musicbrainz.api_client import MusicBrainzAPIClient
from music_assistant.providers.musicbrainz.provider import MusicbrainzProvider
from music_assistant_models.enums import EventType, ExternalID, MediaType
from music_assistant_models.errors import MediaNotFoundError
from music_assistant_models.media_items import Album, Artist, Track

from .catalog import CatalogDisplay
from .changes import Changes, LibraryChanges, isrc_samples
from .evidence import EvidenceClient
from .lookups import (
    LOOKUP_ERRORS,
    Item,
    apple_relations,
    lookup_artists,
    lookup_recordings,
    lookup_releases,
    one_id,
)
from .matching import (
    album_title,
    duration_matches,
    has_cjk,
    japanese_name,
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


def _recordings(
    code: str, duration: int, candidates: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Check the duration against this library track, even for cached candidates."""
    return {
        r["id"]: r
        for r in candidates
        if r.get("id")
        and not r.get("video")
        and code in (r.get("isrcs") or ())
        and duration_matches(duration, r.get("length"))
    }


class MusicBrainzOriginalTitles(PluginProvider):
    """Update display names after imports, including forced library refreshes."""

    _unsubscribe: Callable[[], None] | None = None
    _task: asyncio.Task[None] | None = None
    _requested = False
    _journal: LibraryChanges | None = None
    _next_full: float = 0
    _initial_index = False
    _catalog: CatalogDisplay | None = None

    async def loaded_in_mass(self) -> None:
        # Use the same client, MusicBrainz cache and throttle as the built-in provider.
        self.client = EvidenceClient(MusicBrainzAPIClient(self.mass), self.mass)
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
        if client := getattr(self, "client", None):
            client.close()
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
            self._initial_index = self._journal is not None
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
        # Keep the initial index useful during the first slow scan. Refresh only
        # its journal delta afterwards. A later full reconciliation always rereads
        # the database, including writes from other connections.
        startup = getattr(self, "_initial_index", False) and changes is not None
        self._initial_index = False
        refresh = changes
        # Reconcile on startup and on the first batch after a day, including
        # updates from other connections and previously unavailable metadata.
        if monotonic() >= self._next_full:
            changes = None
        elif changes is not None and not any(changes.values()):
            return
        # If processing fails after consuming a batch, reconcile on the next event.
        deadline = self._next_full
        self._next_full = 0
        incomplete = _incomplete(self)
        # Request priority was added in Music Assistant 2.11.
        with (
            throttle_retry.request_priority(throttle_retry.RequestPriority.LOW)
            if hasattr(throttle_retry, "request_priority")
            else nullcontext()
        ):
            await self._scan(provider, changes)
        if self._catalog:
            if startup and self._journal and refresh is not None:
                await self._journal.include_pending(refresh)
                if any(refresh.values()):
                    await self._catalog.names.refresh_library(refresh)
            else:
                await self._catalog.names.refresh_library(changes)
        self._next_full = monotonic() + 86400 if changes is None else deadline
        if _incomplete(self) != incomplete:
            # Some lookups were unavailable. Reconcile them soon, not tomorrow.
            self._next_full = min(self._next_full, monotonic() + 900)

    async def _items(self, kind: MediaType, changes: Changes | None):
        controller = self.mass.music.get_controller(kind)
        if changes is None:
            # Evidence selection is ordered separately. Use the shared iterator
            # defaults across MA 2.10 (order_by) and 2.11 (sort_field).
            async for item in controller.iter_library_items(library_items_only=False):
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
        tracks_changed = 0
        # Always use the same chronological order for the two solo credits.
        db = self.mass.music.database
        async for identifier, code, duration in isrc_samples(
            db, MediaType.ARTIST, {int(key) for key in unresolved}
        ):
            if len(references[identifier]) < 2 and is_valid_isrc(code):
                references[identifier][code] = duration
        tracks: list[tuple[Track, str]] = []
        async for track in self._items(MediaType.TRACK, changes):
            if not track.duration or {m.provider_domain for m in track.provider_mappings} != {
                "apple_music"
            }:
                continue
            if not (code := one_id(track, ExternalID.ISRC)) or not is_valid_isrc(code):
                continue
            if changes is None and code.startswith("JP") and track.album:
                jp_albums.add(track.album.item_id)
            if not has_cjk(track.name) and track.provider == "library":
                tracks.append((track, code))
                if len(tracks) == 24:
                    tracks_changed += await self._tracks(tracks)
                    tracks.clear()
        if tracks:
            tracks_changed += await self._tracks(tracks)

        candidates = [a for a in artists if len(references.get(a.item_id, {})) == 2]
        for group in batched(candidates, 12, strict=False):
            codes = {code for a in group for code in references[a.item_id]}
            try:
                recordings = await lookup_recordings(self.client, tuple(sorted(codes)))
            except LOOKUP_ERRORS as error:
                self.logger.debug("Artist recording lookup skipped: %s", error)
                continue
            for artist in group:
                try:
                    name = await self._artist_from_tracks(
                        provider, artist, references[artist.item_id], recordings
                    )
                except LOOKUP_ERRORS as error:
                    self.logger.debug("Artist credit lookup skipped: %s", error)
                    continue
                if name:
                    names[artist.item_id] = name
        artists_changed = await self._display_many(
            [(a, names[a.item_id]) for a in artists if a.item_id in names]
        )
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
        by_mbid: dict[str, list[Artist]] = defaultdict(list)
        for artist in artists:
            if artist.mbid:
                by_mbid[artist.mbid].append(artist)
            elif key := apple_id(artist):
                by_apple[key].append(artist)

        for batch in batched(sorted(by_mbid), 24, strict=False):
            try:
                matches = await lookup_artists(self.client, batch)
            except LOOKUP_ERRORS as error:
                self.logger.debug("Artist lookup skipped: %s", error)
                continue
            for key in batch:
                details = matches.get(key)
                if details and details.get("id") == key and (
                    name := japanese_name(details["name"], details.get("country") == "JP")
                ):
                    for artist in by_mbid[key]:
                        names[artist.item_id] = name

        for batch in batched(sorted(by_apple), 10, strict=False):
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
                if key not in matches:
                    continue  # Unknown: do not fall back to weaker evidence.
                artist = by_apple[key][0]
                candidates = matches[key]
                if not candidates:
                    unresolved.add(artist.item_id)
                elif len(candidates) == 1:
                    details = next(iter(candidates.values()))
                    if name := japanese_name(details["name"], details.get("country") == "JP"):
                        names[artist.item_id] = name
        return names, unresolved

    async def _artist_from_tracks(
        self,
        provider: MusicbrainzProvider,
        artist: Artist,
        sample: dict[str, int],
        matches: dict[str, list[dict[str, Any]]],
    ) -> str | None:
        """Require two distinct solo credits and an exact alias for the Apple artist."""
        recordings: set[str] = set()
        credits: set[str] = set()
        for code, duration in sample.items():
            hits = _recordings(code, duration, matches.get(code, []))
            if len(hits) != 1:
                return None
            rid, recording = next(iter(hits.items()))
            credit = recording.get("artist-credit") or []
            if len(credit) != 1 or not (mbid := (credit[0].get("artist") or {}).get("id")):
                return None
            recordings.add(rid)
            credits.add(mbid)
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
            async for identifier, _, _ in isrc_samples(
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
            updates: list[tuple[Item, str]] = []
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
                        updates.append((album, title))
            changed += await self._display_many(updates)
        return changed

    async def _tracks(self, tracks: list[tuple[Track, str]]) -> int:
        try:
            matches = await lookup_recordings(self.client, tuple(sorted({c for _, c in tracks})))
        except LOOKUP_ERRORS as error:
            self.logger.debug("Track lookup skipped: %s", error)
            return 0
        updates: list[tuple[Item, str]] = []
        for track, code in tracks:
            try:
                name = await self._track_name(track, code, matches.get(code, []))
            except LOOKUP_ERRORS as error:
                self.logger.debug("Track edition lookup skipped: %s", error)
                continue
            if name:
                updates.append((track, name))
        return await self._display_many(updates)

    async def _track_name(
        self, track: Track, code: str, candidates: list[dict[str, Any]]
    ) -> str | None:
        hits = _recordings(code, track.duration, candidates)
        if track.mbid:
            hits = {key: row for key, row in hits.items() if key == track.mbid}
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
            hits = {key: row for key, row in hits.items() if key in ids}
        if len(hits) != 1:
            return None
        return japanese_name(next(iter(hits.values())).get("title") or "", code.startswith("JP"))

    async def _display_many(self, updates: list[tuple[Item, str]]) -> int:
        """Revalidate and publish a bounded group of items from the same table."""
        count = 0
        for batch in batched(updates, 64, strict=False):
            if len(batch) == 1:
                count += await self._display(*batch[0])
                continue
            kind = batch[0][0].media_type
            requested = {item.item_id: (item, name) for item, name in batch}
            controller = self.mass.music.get_controller(kind)
            table = controller.db_table
            ids = {int(key) for key in requested}
            current = {
                row.item_id: row async for row in self._items(kind, {kind: ids})
            }
            params = {}
            rows = []
            for key, (item, name) in requested.items():
                if key not in current or not _unchanged(item, current[key]):
                    continue
                i = len(rows)
                rows.append(f"(:i{i}, :old{i}, :new{i})")
                params.update({f"i{i}": int(key), f"old{i}": item.name, f"new{i}": name})
            if not rows:
                continue
            # The journal also guards against mapping changes between the read
            # and the write. Leave concurrent edits for the next sync.
            guard = _guard(self._journal, table, kind)
            db = self.mass.music.database
            async with db.deferred_commit():
                changed = await db.get_rows_from_query(
                    f"WITH edits(id, before_name, after_name) AS (VALUES {','.join(rows)}) "
                    f"UPDATE {table} SET name = edits.after_name FROM edits "
                    f"WHERE {table}.item_id=edits.id AND {table}.name=edits.before_name "
                    f"{guard} RETURNING item_id",
                    params,
                    limit=0,
                )
            ids = {row["item_id"] for row in changed}
            async for updated in self._items(kind, {kind: ids}):
                if updated.name == requested[updated.item_id][1]:
                    self.mass.signal_event(EventType.MEDIA_ITEM_UPDATED, updated.uri, updated)
                    count += 1
        return count

    async def _display(self, item: Item, name: str) -> bool:
        """Change only the display name. Leave search keys, sort keys and mappings alone."""
        controller = self.mass.music.get_controller(item.media_type)
        with suppress(MediaNotFoundError):
            current = await controller.get_library_item(item.item_id)
            if not _unchanged(item, current):
                return False
            guard = _guard(getattr(self, "_journal", None), controller.db_table, item.media_type)
            await self.mass.music.database.execute_write(
                f"UPDATE {controller.db_table} SET name = :new "
                f"WHERE item_id = :id AND name = :old {guard}",
                {"new": name, "id": int(item.item_id), "old": item.name},
            )
            updated = await controller.get_library_item(item.item_id)
            if updated.name == name:
                self.mass.signal_event(EventType.MEDIA_ITEM_UPDATED, updated.uri, updated)
                return True
        return False


def _incomplete(plugin: MusicBrainzOriginalTitles) -> int:
    return getattr(getattr(plugin, "client", None), "incomplete", 0)


def _guard(journal: LibraryChanges | None, table: str, kind: MediaType) -> str:
    if journal is None:
        return ""
    return (
        f"AND NOT EXISTS (SELECT 1 FROM temp.{journal.table} j "
        f"WHERE j.kind='{kind.value}' AND j.item_id={table}.item_id)"
    )


def _unchanged(item: Item, current: Item) -> bool:
    return (
        current.name == item.name
        and eligible(current)
        and current.external_ids == item.external_ids
        and current.provider_mappings == item.provider_mappings
        and (not isinstance(item, Track) or current.duration == item.duration)
    )
