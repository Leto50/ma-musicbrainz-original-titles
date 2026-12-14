"""Offline checks. Run with the Music Assistant image described in the README."""

import sqlite3
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, urlsplit

from music_assistant.providers.musicbrainz_original_titles import (
    MusicBrainzOriginalTitles,
    eligible,
    lookup_releases,
    one_id,
)
from music_assistant.providers.musicbrainz_original_titles.matching import (
    album_title,
    japanese_name,
    matching_recordings,
    recording_at_position,
)
from music_assistant_models.enums import ExternalID
from music_assistant_models.media_items import Artist, ProviderMapping


def artist(name="Example", key="123"):
    return Artist(
        name=name,
        item_id="1",
        provider="library",
        provider_mappings={
            ProviderMapping(provider_domain="apple_music", provider_instance="apple", item_id=key)
        },
    )


def release(**changes):
    return {
        "id": "edition",
        "barcode": "602475356509",
        "status": "Official",
        "title": "少女の日の思い出",
        "release-group": {"id": "group"},
        "artist-credit": [{"artist": {"id": "artist"}}],
        "text-representation": {"language": "jpn"},
        **changes,
    }


class Matching(unittest.TestCase):
    def test_skip_existing_names_and_mixed_providers(self):
        item = artist()
        self.assertTrue(eligible(item))
        self.assertFalse(eligible(artist("日本語")))
        item.provider_mappings.add(
            ProviderMapping(provider_domain="other", provider_instance="other", item_id="2")
        )
        self.assertFalse(eligible(item))

    def test_ambiguous_external_id(self):
        item = artist()
        item.external_ids = {(ExternalID.ISRC, "JPAA02300001"), (ExternalID.ISRC, "JPAA02300002")}
        self.assertIsNone(one_id(item, ExternalID.ISRC))

    def test_script(self):
        self.assertIsNone(japanese_name("Ado", True))
        self.assertIsNone(japanese_name("残夢", False))
        self.assertEqual(japanese_name("残夢", True), "残夢")
        self.assertEqual(japanese_name("ファントムシータ", False), "ファントムシータ")

    def test_editions_with_same_title(self):
        releases = [release(), release(id="other")]
        self.assertEqual(
            album_title("Girlhood Memories", releases, jp_recording=False),
            "少女の日の思い出",
        )

    def test_ambiguous_edition_or_credit(self):
        for other in (
            release(title="別の名前"),
            release(**{"release-group": {"id": "another"}}),
            release(**{"artist-credit": [{"artist": {"id": "other"}}]}),
            release(status="Pseudo-Release"),
        ):
            self.assertIsNone(album_title("Example", [release(), other], jp_recording=True))
        self.assertIsNone(album_title("Example", [release()], jp_recording=True, group_id="other"))

    def test_preserve_edition_and_ep_label(self):
        self.assertEqual(
            album_title("Example Special Edition - EP", [release(title="例")], jp_recording=True),
            "例 Special Edition - EP",
        )

    def test_isrc_and_duration_are_not_always_unique(self):
        matches = matching_recordings(
            200,
            [
                SimpleNamespace(id="a", length=200100, title="歌"),
                SimpleNamespace(id="b", length=201000, title="歌 (Remaster)"),
                SimpleNamespace(id="c", length=150000, title="Short version"),
                SimpleNamespace(id="d", length=None, title="Unknown"),
            ],
        )
        self.assertEqual(set(matches), {"a", "b"})
        track = {"position": 2, "recording": {"id": "a", "isrcs": ["JPAA02300001"]}}
        data = {"media": [{"position": 1, "tracks": [track]}]}
        self.assertEqual(recording_at_position(data, 1, 2, "JPAA02300001"), "a")
        self.assertIsNone(recording_at_position(data, 1, 1, "JPAA02300001"))
        self.assertIsNone(recording_at_position(data, 1, 2, "JPAA02300002"))


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_complete_barcode_response_required(self):
        response = {"offset": 0, "count": 2, "releases": [release()]}
        client = SimpleNamespace(get_data=AsyncMock(return_value=response))
        code = "00602475356509"
        self.assertFalse(await lookup_releases(client, (code,)))
        response["count"] = 1
        self.assertEqual((await lookup_releases(client, (code,)))[code], [release()])
        response["releases"] = [release(barcode="00881061299158")]
        self.assertFalse(await lookup_releases(client, (code,)))

    async def test_match_only_active_unambiguous_musicbrainz_relations(self):
        def link(region, key, *, ended=False):
            return {
                "resource": f"https://music.apple.com/{region}/artist/123",
                "relations": [
                    {
                        "type": "streaming",
                        "ended": ended,
                        "artist": {"name": "テスト", "id": key, "country": "JP"},
                    }
                ],
            }

        rows = [link("jp", "one"), link("gb", "one"), link("fr", "old", ended=True)]
        client = SimpleNamespace(get_data=AsyncMock(return_value={"urls": rows}))
        plugin = SimpleNamespace(client=client)
        resolve = MusicBrainzOriginalTitles._artist_names
        self.assertEqual(await resolve(plugin, [artist()]), ({"1": "テスト"}, set()))
        endpoint = urlsplit(client.get_data.await_args.args[0])
        self.assertEqual(endpoint.path, "url")
        self.assertFalse(endpoint.netloc)
        self.assertIn(rows[0]["resource"], parse_qs(endpoint.query)["resource"])
        rows.append(link("us", "two"))
        self.assertEqual(await resolve(plugin, [artist()]), ({}, set()))

    async def test_only_display_name_changes_and_stale_response_is_ignored(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE artists(item_id INTEGER, name, sort_name, search_name)")
        db.execute("INSERT INTO artists VALUES(1, 'Example', 'Sort', 'example')")

        async def get_item(key):
            return artist(
                db.execute("SELECT name FROM artists WHERE item_id=?", (key,)).fetchone()[0]
            )

        controller = SimpleNamespace(db_table="artists", get_library_item=get_item)
        music = SimpleNamespace(
            database=SimpleNamespace(execute_write=AsyncMock(side_effect=db.execute)),
            get_controller=lambda _: controller,
        )
        mass = SimpleNamespace(music=music, signal_event=Mock())
        plugin = SimpleNamespace(mass=mass)
        update = MusicBrainzOriginalTitles._display
        self.assertTrue(await update(plugin, artist(), "テスト"))
        self.assertFalse(await update(plugin, artist(), "誤り"))
        self.assertEqual(
            db.execute("SELECT * FROM artists").fetchone(), (1, "テスト", "Sort", "example")
        )
        mass.signal_event.assert_called_once()
