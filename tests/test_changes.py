"""Exercise change tracking on the same SQLite connection used by the server."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from music_assistant.helpers.database import DatabaseConnection
from music_assistant.providers.musicbrainz_original_titles import MusicBrainzOriginalTitles
from music_assistant.providers.musicbrainz_original_titles.changes import LibraryChanges, isrc_samples
from music_assistant.providers.musicbrainz_original_titles.presentation import DisplayNames
from music_assistant_models.enums import MediaType

ARTIST, ALBUM, TRACK = MediaType.ARTIST, MediaType.ALBUM, MediaType.TRACK


class ChangeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.db = DatabaseConnection(":memory:")
        await self.db.setup()
        self.addAsyncCleanup(self.db.close)
        self.write = self.db.execute_write
        for schema in (
            "artists(item_id INTEGER PRIMARY KEY, name TEXT)",
            "albums(item_id INTEGER PRIMARY KEY, name TEXT)",
            "tracks(item_id INTEGER PRIMARY KEY, name TEXT, duration, favorite, timestamp_added)",
            "provider_mappings(media_type, item_id, provider_domain, provider_item_id, url, "
            "UNIQUE(media_type,provider_domain,provider_item_id))",
            "external_id_lookup(media_type, item_id, external_id_type, external_id)",
            "album_tracks(track_id, album_id, disc_number, track_number)",
            "track_artists(track_id, artist_id)",
        ):
            await self.write("CREATE TABLE " + schema)
        await self.write("INSERT INTO artists VALUES(9, '歌手')")
        await self.write("INSERT INTO albums VALUES(8, 'アルバム'), (7, 'Album'), (6, 'Other')")
        await self.write("INSERT INTO tracks VALUES(1, '夜明け', 200, 1, 1)")
        await self.write(
            "INSERT INTO provider_mappings VALUES "
            "('artist',9,'apple_music','19',NULL),('album',8,'apple_music','18',NULL),"
            "('album',7,'apple_music','Album',NULL),"
            "('track',1,'apple_music','11','https://music.apple.com/fr/album/a/18?i=11')"
        )
        await self.write("INSERT INTO track_artists VALUES(1,9)")
        await self.write("INSERT INTO album_tracks VALUES(1,8,1,1),(1,7,1,1)")
        await self.write("INSERT INTO external_id_lookup VALUES('track',1,'isrc','JPABC2400001')")
        self.mass = SimpleNamespace(music=SimpleNamespace(database=self.db))
        self.names = DisplayNames(self.mass)
        await self.names.refresh_library()
        self.journal = LibraryChanges(self.db)
        await self.journal.install()
        self.addAsyncCleanup(self.journal.close)
        self.scan = AsyncMock()
        self.plugin = SimpleNamespace(
            _journal=self.journal,
            _catalog=SimpleNamespace(names=self.names),
            _scan=self.scan,
            _next_full=float("inf"),
        )

    async def sync(self):
        await MusicBrainzOriginalTitles._sync(self.plugin, None)

    async def test_no_work_on_empty_sync_favorite_or_same_name(self):
        await self.write("UPDATE tracks SET favorite=0, name=name")
        await self.sync()
        self.scan.assert_not_awaited()

    async def test_no_events_required_and_multiple_changes_collapse(self):
        await self.write("INSERT INTO tracks VALUES(2, 'Dawn', 195, 1, 2)")
        await self.write("INSERT INTO track_artists VALUES(2,9)")
        await self.write("INSERT INTO album_tracks VALUES(2,8,1,2)")
        await self.write("INSERT INTO provider_mappings VALUES('track',2,'apple_music','12',NULL)")
        await self.write("UPDATE tracks SET name='朝' WHERE item_id=2")
        await self.sync()
        self.scan.assert_awaited_once_with(None, {TRACK: {2}, ALBUM: {8}, ARTIST: {9}})
        self.assertEqual(self.names.library["apple_music", TRACK, "12"], "朝")
        await self.sync()
        self.scan.assert_awaited_once()

    async def test_own_rename_is_ignored_but_concurrent_edits_survive(self):
        await self.write("UPDATE tracks SET name='Dawn' WHERE item_id=1")

        async def rename(provider, changes):
            await self.write("UPDATE tracks SET name='夜明け' WHERE item_id=1")
            await self.write("UPDATE albums SET name='Another album' WHERE item_id=6")

        self.scan.side_effect = rename
        await self.sync()
        self.scan.side_effect = None
        await self.sync()
        self.assertEqual(self.scan.await_count, 2)
        self.assertEqual(self.scan.await_args.args[1], {TRACK: set(), ALBUM: {6}, ARTIST: set()})
        await self.write("UPDATE tracks SET duration=199, name='夜明け' WHERE item_id=1")
        await self.sync()
        self.assertEqual(self.scan.await_args.args[1][TRACK], {1})

    async def test_mixed_moved_and_deleted_mappings_remove_stale_labels(self):
        key = ("apple_music", TRACK, "11")
        await self.write("INSERT INTO provider_mappings VALUES('track',1,'other','x',NULL)")
        await self.sync()
        self.assertNotIn(key, self.names.saved)
        self.assertNotIn(("library", TRACK, "1"), self.names.library)
        await self.write("DELETE FROM provider_mappings WHERE provider_domain='other'")
        await self.sync()
        self.assertEqual(self.names.library[key], "夜明け")
        await self.write("INSERT INTO tracks VALUES(2,'新曲',180,1,2)")
        await self.write(
            "INSERT INTO provider_mappings VALUES('track',2,'apple_music','11',NULL) "
            "ON CONFLICT DO UPDATE SET item_id=excluded.item_id"
        )
        await self.sync()
        self.assertEqual(self.names.library[key], "新曲")
        self.assertNotIn(("library", TRACK, "1"), self.names.library)
        await self.write("DELETE FROM tracks WHERE item_id=2")
        await self.sync()
        self.assertNotIn(key, self.names.library)
        self.assertNotIn(key, self.names.saved)

    async def test_album_alias_follows_edition_and_track_links(self):
        alias = ("library", ALBUM, "7")
        self.assertEqual(self.names.name(alias, "Album"), "アルバム")
        await self.write("UPDATE albums SET name='夕方' WHERE item_id=8")
        await self.sync()
        self.assertEqual(self.names.name(alias, "Album"), "夕方")
        await self.write("DELETE FROM album_tracks WHERE album_id=7")
        await self.sync()
        self.assertEqual(self.names.name(alias, "Album"), "Album")

    async def test_matching_reads_old_solo_credits_and_rejects_ambiguous_evidence(self):
        async def sample():
            return [row async for row in isrc_samples(self.db, ARTIST, {9})]

        self.assertEqual(await sample(), [("9", "JPABC2400001", 200)])
        await self.write("INSERT INTO track_artists VALUES(1,10)")
        self.assertFalse(await sample())
        await self.write("DELETE FROM track_artists WHERE artist_id=10")
        await self.write("INSERT INTO external_id_lookup VALUES('track',1,'isrc','JPABC2400002')")
        self.assertFalse(await sample())
        self.assertFalse([row async for row in isrc_samples(self.db, ALBUM, {8})])

    async def test_reconciliation_after_failure_and_deadline(self):
        await self.write("UPDATE albums SET name='Example'")
        self.scan.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            await self.sync()
        self.scan.side_effect = None
        await self.sync()
        self.scan.assert_awaited_with(None, None)
        self.scan.reset_mock()
        await self.sync()
        self.scan.assert_not_awaited()
        self.plugin._next_full = 0
        await self.sync()
        self.scan.assert_awaited_once_with(None, None)

    async def test_isolated_and_reversible_journal(self):
        other = LibraryChanges(self.db)
        await other.install()
        await self.journal.close()
        await self.write("UPDATE albums SET name='Example' WHERE item_id=7")
        self.assertEqual((await other.take({}))[ALBUM], {7})
        await other.close()
        for schema in ("sqlite_master", "sqlite_temp_master"):
            self.assertFalse(
                await self.db.get_rows_from_query(
                    f"SELECT name FROM {schema} WHERE name LIKE 'mb_titles_%'"
                )
            )
