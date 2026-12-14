"""Display original Japanese names for Apple Music library items in Music Assistant."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import suppress
from itertools import batched
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

from aiohttp import ClientError
from music_assistant.helpers.external_ids import (
    external_id_lookup_values,
    is_valid_barcode,
    normalize_external_id,
)
from music_assistant.models.plugin import PluginProvider
from music_assistant.providers.musicbrainz.api_client import MusicBrainzAPIClient
from music_assistant.providers.musicbrainz.provider import MusicbrainzProvider
from music_assistant_models.enums import EventType, ExternalID
from music_assistant_models.errors import MediaNotFoundError, MusicAssistantError
from music_assistant_models.media_items import Album, Artist, Track

from .matching import (
    album_title,
    artist_relations,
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

type Item = Artist | Album | Track
type Release = dict[str, Any]
LOOKUP_ERRORS = (ClientError, MusicAssistantError, TimeoutError, ValueError)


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


def one_id(item: Item, kind: ExternalID) -> str | None:
    values = {normalize_external_id(k, v) for k, v in item.external_ids if k == kind}
    return values.pop() if len(values) == 1 else None


def apple_id(artist: Artist) -> str | None:
    ids = {m.item_id for m in artist.provider_mappings if m.item_id.isdecimal()}
    return ids.pop() if len(ids) == 1 else None


async def lookup_releases(
    client: MusicBrainzAPIClient, barcodes: tuple[str, ...]
) -> dict[str, list[Release]]:
    """Read the actual edition fields omitted by MA's slim barcode model."""
    variants = {
        variant
        for code in barcodes
        for variant in external_id_lookup_values(ExternalID.BARCODE, code)
        if variant.isdigit()
    }
    query = " OR ".join(f"barcode:{value}" for value in sorted(variants))
    result = await client.get_data("release", query=query, limit="100")
    if not result or result.get("offset") != 0:
        return {}
    releases = result.get("releases") or []
    if result.get("count") != len(releases):
        return {}
    matches: dict[str, list[Release]] = defaultdict(list)
    for release in releases:
        value = release.get("barcode")
        if not value or value not in variants:
            return {}
        matches[normalize_external_id(ExternalID.BARCODE, value)].append(release)
    return matches


class MusicBrainzOriginalTitles(PluginProvider):
    """Update display names after imports, including forced library refreshes."""

    _unsubscribe: Callable[[], None] | None = None
    _task: asyncio.Task[None] | None = None
    _requested = False

    async def loaded_in_mass(self) -> None:
        # Use the same client, MusicBrainz cache and throttle as the built-in provider.
        self.client = MusicBrainzAPIClient(self.mass)
        self._unsubscribe = self.mass.subscribe(
            self._schedule,
            (
                EventType.MUSIC_SYNC_COMPLETED,
                EventType.MEDIA_ITEM_ADDED,
                EventType.MEDIA_ITEM_UPDATED,
            ),
        )
        self._schedule()

    async def unload(self, is_removed: bool = False) -> None:
        if self._unsubscribe:
            self._unsubscribe()
            self._unsubscribe = None
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        await super().unload(is_removed)

    def _schedule(self, event: MassEvent | None = None) -> None:
        if not self._unsubscribe:
            return
        if event and event.event != EventType.MUSIC_SYNC_COMPLETED:
            # Our own notifications already have a Japanese name.
            if not isinstance(event.data, (Artist, Album, Track)) or not eligible(event.data):
                return
        self._requested = True
        if self._task is None or self._task.done():
            self._task = self.mass.create_task(self._run(), eager_start=False)

    async def _run(self) -> None:
        while self._requested:
            await asyncio.sleep(2)  # coalesce related adds and metadata updates
            self._requested = False
            provider = self.mass.get_provider("musicbrainz")
            if not isinstance(provider, MusicbrainzProvider):
                return
            try:
                await self._scan(provider)
            except LOOKUP_ERRORS as error:
                self.logger.warning("Display scan interrupted: %s", error)

    async def _scan(self, provider: MusicbrainzProvider) -> None:
        artists = [
            artist
            async for artist in self.mass.music.artists.iter_library_items(library_items_only=False)
            if eligible(artist)
        ]
        names, unresolved = await self._artist_names(artists)
        # Keep a bounded sample only for artists with no direct identity.
        references: dict[str, dict[str, int]] = defaultdict(dict)
        jp_albums: set[str] = set()
        tracks_changed = artists_changed = 0
        async for track in self.mass.music.tracks.iter_library_items(
            order_by="timestamp_added", library_items_only=False
        ):
            if not track.duration or {m.provider_domain for m in track.provider_mappings} != {
                "apple_music"
            }:
                continue
            if not (code := one_id(track, ExternalID.ISRC)):
                continue
            if code.startswith("JP"):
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

        albums_changed = await self._albums(jp_albums)
        self.logger.info(
            "Display scan finished: %d artists, %d albums, %d tracks renamed",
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
            # These URLs are MusicBrainz relation keys only. No request goes to Apple.
            requested = {
                f"https://music.apple.com/{region}/artist/{key}": key
                for key in batch
                for region in ("fr", "gb", "us", "jp")
            }
            endpoint = "url?" + urlencode({"resource": list(requested)}, doseq=True)
            try:
                result = await self.client.get_data(endpoint, inc="artist-rels")
            except LOOKUP_ERRORS as error:
                self.logger.debug("Artist relations skipped: %s", error)
                continue
            if not result or "urls" not in result:
                continue
            matches = artist_relations(result, requested)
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

    async def _albums(self, jp_albums: set[str]) -> int:
        by_code: dict[str, list[Album]] = defaultdict(list)
        async for album in self.mass.music.albums.iter_library_items(library_items_only=False):
            if (
                eligible(album)
                and (code := one_id(album, ExternalID.BARCODE))
                and is_valid_barcode(code)
            ):
                by_code[code].append(album)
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
