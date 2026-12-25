"""Regression tests for independent track batches and shared release evidence."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from music_assistant.providers.musicbrainz_original_titles.lookups import AlbumLinks
from music_assistant.providers.musicbrainz_original_titles.remasters import index_positions
from music_assistant.providers.musicbrainz_original_titles.tracks import display_tracks
from music_assistant_models.enums import MediaType
from music_assistant_models.media_items import Artist, ItemMapping, UniqueList
from test_tracks import CODE, artist, mapping, recording, results, track


def linked(number, album):
    key = str(number)
    return replace(
        track(key, f"JPABC{number:07d}"),
        provider_mappings={mapping(key, f"https://music.apple.com/fr/album/{album}?i={key}")},
    )


def relation(album, rid):
    return {
        "resource": f"https://music.apple.com/fr/album/{album}",
        "relations": [{"type": "streaming", "release": {"id": rid, "title": "夜明け"}}],
    }


def edition(rid, *numbers):
    return {
        "id": rid,
        "status": "Official",
        "media": [
            {
                "position": 1,
                "tracks": [
                    {"position": number, "recording": recording(isrcs=[])} for number in numbers
                ],
            }
        ],
    }


class TrackBatchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.lookup = AsyncMock(return_value=[])
        self.mass = SimpleNamespace(
            music=SimpleNamespace(
                artists=SimpleNamespace(get_library_items_by_prov_id=self.lookup)
            ),
        )
        self.client = SimpleNamespace(get_data=AsyncMock(), logger=Mock())
        self.retry = set()

    async def show(self, rows):
        return await display_tracks(
            self.mass, self.client, rows, AlbumLinks(self.client), retry=self.retry
        )

    async def test_publish_before_next_batch_and_edition_fallback(self):
        rows = [linked(n, 12) for n in range(1, 26)]
        published = []

        async def respond(endpoint, **kwargs):
            if endpoint == "recording" and "JPABC0000001" in kwargs["query"]:
                return results(recording("JPABC0000001"))
            self.assertEqual(published[0], ("1", "夜明け"))
            if endpoint == "recording":
                return results(recording("JPABC0000025"))
            self.assertEqual(published[1], ("25", "夜明け"))
            if endpoint.startswith("url?"):
                return {"urls": [relation(12, "r")]}
            return edition("r", 2)

        self.client.get_data.side_effect = respond
        await display_tracks(
            self.mass,
            self.client,
            rows,
            AlbumLinks(self.client),
            retry=self.retry,
            publish=lambda before, after: published.append((before.item_id, after.name)),
        )
        self.assertEqual(published, [("1", "夜明け"), ("25", "夜明け"), ("2", "夜明け")])
        self.assertFalse(self.retry)

    async def test_timeout_does_not_consume_the_next_lot(self):
        rows = [track(str(n), f"JPABC{n:07d}") for n in range(1, 49)]
        self.client.get_data.side_effect = [TimeoutError(), results(recording("JPABC0000048"))]
        shown = await self.show(rows)
        self.assertEqual(self.retry, {str(n) for n in range(1, 25)})
        self.assertEqual(self.client.get_data.await_count, 2)
        self.assertEqual(shown[-1].name, "夜明け")
        self.assertIs(shown[0], rows[0])

    async def test_incomplete_and_localized_tracks_do_not_trigger_requests(self):
        rows = [
            replace(track("1"), external_ids=set(), duration=0),
            replace(track("2"), external_ids=set()),
            replace(track("3"), name="夜明け", artists=UniqueList([artist(name="さくら")])),
            replace(track("4"), name="夜明け"),
        ]
        self.lookup.return_value = [
            Artist(provider="library", item_id="1", name="テスト", provider_mappings={mapping()})
        ]
        shown = await self.show(rows)
        self.assertEqual(self.retry, {"1", "2"})
        self.client.get_data.assert_not_awaited()
        self.assertIs(shown[2], rows[2])
        self.assertEqual(shown[3].artist_str, "テスト")

    async def test_unreleased_track_needs_a_single_recording_for_its_isrc(self):
        row = replace(linked(1, 12), duration=0)
        hit = recording("JPABC0000001")
        for hits, name in (
            ([hit], "夜明け"),
            ([hit, dict(hit, id="other")], "Dawn"),
            ([hit, dict(hit, id="clip", video=True)], "夜明け"),
            ([dict(hit, video=True)], "Dawn"),
            ([], "Dawn"),
        ):
            with self.subTest(hits=len(hits), name=name):
                self.retry.clear()
                self.client.get_data.reset_mock()
                self.client.get_data.return_value = results(*hits)
                (shown,) = await self.show([row])
                self.assertEqual((shown.name, shown.duration), (name, 0))
                # An edition's track position alone is not enough without a duration.
                self.client.get_data.assert_awaited_once()
                # The duration comes with the release. This is never a confirmed miss.
                self.assertEqual(self.retry, {"1"})

    async def test_existing_title_does_not_hide_unresolved_solo_credit(self):
        self.client.get_data.return_value = results(recording())
        (shown,) = await self.show([replace(track(), name="朝")])
        self.assertEqual((shown.name, shown.artist_str), ("朝", "テスト"))
        self.assertFalse(self.retry)

    async def test_reused_isrc_still_checks_each_duration(self):
        self.client.get_data.return_value = results(recording())
        rows = [track("1"), replace(track("2"), duration=300)]
        shown = await self.show(rows)
        self.client.get_data.assert_awaited_once_with(
            "recording", query=f"isrc:{CODE}", limit="100"
        )
        self.assertEqual([x.name for x in shown], ["夜明け", "Dawn"])
        self.assertFalse(self.retry)

    async def test_all_link_groups_share_a_single_official_edition(self):
        rows = [linked(n, 100 + n) for n in range(1, 13)]
        self.client.get_data.side_effect = [
            results(),
            {"urls": [relation(100 + n, "r") for n in range(1, 11)]},
            {"urls": [relation(111, "r"), relation(112, "r")]},
            edition("r", *range(1, 13)),
        ]
        shown = await self.show(rows)
        self.assertEqual([x.name for x in shown], ["夜明け"] * 12)
        self.assertEqual(self.client.get_data.await_count, 4)
        self.assertFalse(self.retry)

    async def test_failed_release_does_not_block_another_release(self):
        self.client.get_data.side_effect = [
            results(),
            {"urls": [relation(11, "a"), relation(12, "b")]},
            TimeoutError(),
            edition("b", 2),
        ]
        shown = await self.show([linked(1, 11), linked(2, 12)])
        self.assertEqual([x.name for x in shown], ["Dawn", "夜明け"])
        self.assertEqual(self.retry, {"1"})

    async def test_missing_relations_are_not_confused_with_unlinked_albums(self):
        self.client.get_data.side_effect = [results(), TimeoutError()]
        await self.show([linked(1, 11), linked(2, 12)])
        self.assertEqual(self.retry, {"1", "2"})
        self.assertEqual(self.client.get_data.await_count, 2)

    def test_duplicate_positions_stay_ambiguous(self):
        rows = index_positions(edition("r", 1, 2, 1, 1))
        self.assertFalse(rows[1, 1])
        self.assertEqual(rows[1, 2]["position"], 2)

    async def test_one_remaster_search_and_one_group_listing_per_album(self):
        album = ItemMapping(
            item_id="11", name="First", provider="apple_music", media_type=MediaType.ALBUM
        )
        rows = [
            replace(linked(n, 11), version="2017 Remaster", name=f"Dawn {n}", album=album)
            for n in (1, 2, 3)
        ]
        release = {
            "id": "official",
            "status": "Official",
            "title": "First",
            "release-group": {"id": "rg"},
            "artist-credit": [{"name": "Example", "artist": {"id": "band"}}],
        }
        original = edition("official", 1, 2, 3)
        alias = edition("alias", 1, 2, 3)
        alias["status"] = "Pseudo-Release"
        for n, row in enumerate(alias["media"][0]["tracks"], 1):
            row.update(length=193000, title=f"Dawn {n}")
            row["recording"]["id"] = f"song{n}"
            original["media"][0]["tracks"][n - 1]["recording"]["id"] = f"song{n}"
        alias["media"][0]["tracks"][2]["recording"]["id"] = "other"
        self.client.get_data.side_effect = [
            results(),
            {"urls": []},
            {"offset": 0, "count": 1, "releases": [release]},
            {"release-count": 2, "releases": [original, alias]},
        ]
        shown = await self.show(rows)
        self.assertEqual([t.name for t in shown], ["夜明け", "夜明け", "Dawn 3"])
        self.assertEqual(self.client.get_data.await_count, 4)
        self.assertFalse(self.retry)
