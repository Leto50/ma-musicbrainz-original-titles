"""Integration checks with the installed Music Assistant controllers and a disposable library."""

import tempfile
import unittest
from collections import Counter
from time import monotonic
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from music_assistant.controllers.music.controller import MusicController
from music_assistant.helpers import throttle_retry
from music_assistant.mass import MusicAssistant
from music_assistant.providers import musicbrainz_original_titles as plugin_module
from music_assistant.providers.musicbrainz_original_titles import MusicBrainzOriginalTitles
from music_assistant.providers.musicbrainz_original_titles.changes import LibraryChanges
from music_assistant.providers.musicbrainz_original_titles.evidence import EvidenceClient
from music_assistant.providers.musicbrainz_original_titles.presentation import DisplayNames
from music_assistant_models.enums import ExternalID, MediaType
from music_assistant_models.errors import InvalidDataError


class ScanTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        path = self.enterContext(tempfile.TemporaryDirectory())
        mass = MusicAssistant(path, path)
        mass.config = Mock()
        mass.config.get_raw_core_config_value.return_value = "GLOBAL"
        mass.cache = SimpleNamespace(get_all=AsyncMock(return_value={}), set=AsyncMock())
        mass.signal_event = Mock()
        mass.music = MusicController(mass)
        self.addAsyncCleanup(mass.music.close)
        await mass.music._setup_database()
        self.db = mass.music.database
        self.calls = []
        self.priorities = []
        self.plugin = object.__new__(MusicBrainzOriginalTitles)
        self.plugin.mass = mass
        self.plugin.logger = Mock()
        self.plugin.client = EvidenceClient(
            SimpleNamespace(get_data=self.fetch, logger=Mock()), mass
        )
        self.addCleanup(self.plugin.client.close)
        self.names = DisplayNames(mass)
        self.plugin._catalog = SimpleNamespace(names=self.names)

    async def start_index(self):
        journal = LibraryChanges(self.db)
        self.plugin._journal = journal
        self.addAsyncCleanup(journal.close)
        await journal.install()
        await self.names.refresh_library()
        self.plugin._initial_index = True
        self.names.refresh_library = AsyncMock(wraps=self.names.refresh_library)

    async def add(self, kind, i):
        if kind == MediaType.ARTIST:
            columns, values = "artist_type", "'singer'"
            ext, code = ExternalID.MB_ARTIST, f"12345678-1234-1234-1234-{i:012d}"
        elif kind == MediaType.TRACK:
            columns, values = "duration, version", "200, ''"
            ext, code = ExternalID.ISRC, f"JPABC{i:07d}"
        else:
            columns, values = "album_type, version", "'album', ''"
            ext, code = ExternalID.BARCODE, "00602475356509"
        await self.db.execute_write(
            f"INSERT INTO {kind.value}s "
            f"(item_id,name,sort_name,metadata,search_name,search_sort_name,{columns}) "
            f"VALUES (:id,'Song','Sort','{{}}','song','sort',{values})",
            {"id": i},
        )
        await self.db.execute_write(
            "INSERT INTO provider_mappings "
            "(media_type,item_id,provider_domain,provider_instance,provider_item_id,audio_format) "
            "VALUES (:kind,:id,'apple_music','apple_music--test',:key,'{}')",
            {"kind": kind.value, "id": i, "key": str(i + 100)},
        )
        await self.db.execute_write(
            "INSERT INTO external_id_lookup (media_type,item_id,external_id_type,external_id) "
            "VALUES (:kind,:id,:ext,:code)",
            {"kind": kind.value, "id": i, "ext": ext.value, "code": code},
        )

    async def fetch(self, endpoint, query, **kwargs):
        self.calls.append(endpoint)
        if hasattr(throttle_retry, "current_priority"):
            self.priorities.append(throttle_retry.current_priority())
        keys = [term.partition(":")[2] for term in query.split(" OR ")]
        if endpoint == "recording":
            rows = [
                {"id": key, "title": "夜明け", "length": 200000, "isrcs": [key]} for key in keys
            ]
        elif endpoint == "artist":
            rows = [{"id": key, "name": "歌手", "country": "JP"} for key in keys]
        elif endpoint == "release":
            rows = [
                {
                    "id": "release",
                    "status": "Official",
                    "title": "アルバム",
                    "barcode": "602475356509",
                    "release-group": {"id": "group"},
                    "artist-credit": [{"artist": {"id": "artist"}}],
                }
            ]
        else:
            raise AssertionError(endpoint)
        return {"count": len(rows), "offset": 0, endpoint + "s": rows}

    async def test_real_full_incremental_and_empty_sync(self):
        for i in range(1, 26):
            await self.add(MediaType.TRACK, i)
        for i in (1, 2):
            await self.add(MediaType.ARTIST, i)
        await self.add(MediaType.ALBUM, 1)
        await self.start_index()
        await self.plugin._sync(None)
        self.assertEqual(Counter(self.calls), {"artist": 1, "recording": 2, "release": 1})
        if hasattr(throttle_retry, "RequestPriority"):
            self.assertEqual(set(self.priorities), {throttle_retry.RequestPriority.LOW})
        self.assertEqual(self.plugin.mass.signal_event.call_count, 28)
        self.assertEqual(self.names.library["apple_music", MediaType.TRACK, "125"], "夜明け")
        self.assertEqual(self.names.library["apple_music", MediaType.ARTIST, "101"], "歌手")
        self.assertEqual(self.names.library["apple_music", MediaType.ALBUM, "101"], "アルバム")
        self.assertIsNotNone(self.names.refresh_library.await_args.args[0])
        self.names.refresh_library.reset_mock()
        await self.plugin._sync(None)
        self.names.refresh_library.assert_not_awaited()
        self.assertEqual(len(self.calls), 4)
        await self.add(MediaType.TRACK, 26)
        await self.plugin._sync(None)
        self.assertEqual(self.calls[-1], "recording")
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(self.names.library["apple_music", MediaType.TRACK, "126"], "夜明け")
        self.assertEqual(self.names.refresh_library.await_args.args[0][MediaType.TRACK], {26})
        await self.plugin._sync(None)
        self.names.refresh_library.assert_awaited_once()

    async def test_concurrent_edits_skip_only_changed_rows(self):
        for i in range(1, 4):
            await self.add(MediaType.TRACK, i)
        await self.start_index()
        pending = [x async for x in self.plugin._items(MediaType.TRACK, None)]
        await self.db.execute_write("UPDATE tracks SET duration=90 WHERE item_id=1")
        await self.db.execute_write("UPDATE provider_mappings SET url='changed' WHERE item_id=2")
        changed = await self.plugin._display_many([(row, "テスト") for row in pending])
        self.assertEqual(changed, 1)
        rows = await self.db.get_rows_from_query(
            "SELECT name, sort_name, search_name FROM tracks ORDER BY item_id"
        )
        self.assertEqual([row["name"] for row in rows], ["Song", "Song", "テスト"])
        self.assertTrue(all(row["sort_name"] == "Sort" and row["search_name"] == "song" for row in rows))

    async def test_unavailable_batch_does_not_skip_later_rows(self):
        for i in range(1, 26):
            await self.add(MediaType.TRACK, i)
        await self.start_index()
        self.plugin.client.client.get_data = AsyncMock(
            side_effect=[TimeoutError(), await self.fetch("recording", "isrc:JPABC0000025")]
        )
        await self.plugin._sync(None)
        self.assertEqual(self.plugin.client.client.get_data.await_count, 2)
        self.assertEqual(self.plugin.mass.signal_event.call_count, 1)
        self.assertNotIn(("apple_music", MediaType.TRACK, "101"), self.names.library)
        self.assertEqual(self.names.library["apple_music", MediaType.TRACK, "125"], "夜明け")

    async def test_failed_edition_detail_is_reconciled_soon(self):
        """Only the single-edition request fails. Both batched searches succeed."""
        await self.add(MediaType.TRACK, 1)
        await self.add(MediaType.ALBUM, 1)
        await self.db.execute_write(
            "INSERT INTO album_tracks (track_id,album_id,disc_number,track_number) VALUES (1,1,1,1)"
        )
        await self.start_index()
        details = []

        async def fetch(endpoint, **kwargs):
            if endpoint.startswith("release/"):
                details.append(endpoint)
                raise TimeoutError
            data = await self.fetch(endpoint, **kwargs)
            if endpoint == "recording":
                # Two recordings share the ISRC: only the edition can tell them apart.
                data["recordings"].append(data["recordings"][0] | {"id": "other"})
                data["count"] = 2
            return data

        self.plugin.client.client.get_data = fetch
        await self.plugin._sync(None)
        self.assertEqual(len(details), 1)
        self.assertNotIn(("apple_music", MediaType.TRACK, "101"), self.names.library)
        self.assertLess(self.plugin._next_full - monotonic(), 1000)

    async def test_failed_artist_detail_is_reconciled_soon_but_not_an_invalid_one(self):
        for error, soon in ((TimeoutError(), True), (InvalidDataError("unknown"), False)):
            with self.subTest(error=type(error).__name__):
                artist = SimpleNamespace(item_id="1")
                self.plugin._journal = None
                self.plugin._next_full = 0
                self.plugin._artist_from_tracks = AsyncMock(side_effect=error)
                self.plugin._artist_names = AsyncMock(return_value=({}, {"1"}))

                async def items(kind, changes, artist=artist):
                    if kind == MediaType.ARTIST:
                        yield artist

                async def samples(*args):
                    for i in (1, 2):
                        yield "1", f"JPABC{i:07d}", 200

                self.plugin._items = items
                with (
                    patch.object(plugin_module, "eligible", return_value=True),
                    patch.object(plugin_module, "isrc_samples", samples),
                ):
                    await self.plugin._sync(None)
                self.plugin._artist_from_tracks.assert_awaited_once()
                self.assertEqual(self.plugin._next_full - monotonic() < 1000, soon)
