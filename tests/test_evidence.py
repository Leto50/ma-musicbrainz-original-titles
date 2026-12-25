"""Offline concurrency and evidence lifecycle checks across catalog and scan requests."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from music_assistant.providers.musicbrainz_original_titles import evidence
from music_assistant.providers.musicbrainz_original_titles.evidence import EvidenceClient
from music_assistant.providers.musicbrainz_original_titles.lookups import (
    apple_relations,
    lookup_artists,
    lookup_recordings,
    lookup_releases,
)

from test_display import release
from test_tracks import CODE, OTHER, recording, results


class Cache:
    def __init__(self):
        self.rows = {}
        self.reads = 0

    async def get_all(self, *, provider):
        self.reads += 1
        return self.rows.copy()

    async def set(self, *, key, data, expiration, provider):
        self.rows[key] = data


class EvidenceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.mass = SimpleNamespace(cache=Cache())
        self.raw = SimpleNamespace(get_data=AsyncMock(return_value=results()), logger=Mock())
        self.client = self.new_client()

    def new_client(self):
        client = EvidenceClient(self.raw, self.mass)
        self.addCleanup(client.close)
        return client

    async def test_overlapping_lists_send_each_code_once_and_reuse_new_subsets(self):
        codes = tuple(f"JPABC24{i:05d}" for i in range(25))
        a, b = await asyncio.gather(
            lookup_recordings(self.client, codes[:24]),
            lookup_recordings(self.client, codes[1:]),
        )
        self.assertEqual(a, {code: [] for code in codes[:24]})
        self.assertEqual(b, {code: [] for code in codes[1:]})
        await lookup_recordings(self.client, codes[::2])
        calls = self.raw.get_data.await_args_list
        self.assertEqual(len(calls), 2)
        terms = [term for call in calls for term in call.kwargs["query"].split(" OR ")]
        self.assertCountEqual(terms, [f"isrc:{code}" for code in codes])
        self.assertEqual(self.mass.cache.reads, 1)
        self.assertEqual(self.client.stats["shared"], 23)

    async def test_merge_disjoint_and_retain_multiple_candidates_per_isrc(self):
        shared = recording(isrcs=[CODE, OTHER], releases=[{"title": "unused"}])
        self.raw.get_data.return_value = results(shared, recording(id="extra"))
        a, b = await asyncio.gather(
            lookup_recordings(self.client, (CODE,)),
            lookup_recordings(self.client, (OTHER,)),
        )
        self.raw.get_data.assert_awaited_once()
        self.assertEqual(len(a[CODE]), 2)
        self.assertNotIn("releases", a[CODE][0])
        self.assertEqual(b[OTHER], a[CODE][:1])
        self.assertEqual(b, await lookup_recordings(self.new_client(), (OTHER,)))
        self.raw.get_data.assert_awaited_once()

    async def test_restart_expiry_uses_original_observation_time(self):
        self.raw.get_data.return_value = results(recording())
        with patch.object(evidence, "time", return_value=10000):
            await lookup_recordings(self.client, (CODE, OTHER))
        with patch.object(evidence, "time", return_value=13599):
            await lookup_recordings(self.new_client(), (CODE, OTHER))
            self.raw.get_data.assert_awaited_once()
        with patch.object(evidence, "time", return_value=13601):
            self.raw.get_data.return_value = results()
            await lookup_recordings(self.new_client(), (CODE, OTHER))
            self.raw.get_data.assert_awaited_with("recording", query=f"isrc:{OTHER}", limit="100")
        self.assertEqual(self.raw.get_data.await_count, 2)

    async def test_unrelated_or_truncated_response_cannot_create_negative_evidence(self):
        for response in (None, results(recording(OTHER)), dict(results(recording()), count=101)):
            self.raw.get_data.return_value = response
            client = self.new_client()
            # Absent means unknown. An empty list would be a confirmed miss.
            self.assertEqual(await lookup_recordings(client, (CODE,)), {})
            self.assertEqual(client.incomplete, 1)
        self.assertFalse(self.mass.cache.rows)

    async def test_split_overflow_but_cap_recursion(self):
        self.raw.get_data.side_effect = [
            dict(results(recording()), count=101),
            results(recording()),
            results(recording(OTHER, id="other")),
        ]
        rows = await lookup_recordings(self.client, (CODE, OTHER))
        self.assertEqual(rows[CODE], [recording()])
        self.assertEqual(rows[OTHER], [recording(OTHER, id="other")])
        self.raw.get_data.reset_mock(side_effect=True)
        self.raw.get_data.return_value = dict(results(), count=101)
        codes = tuple(f"JPABC24{i:05d}" for i in range(100, 120))
        self.assertEqual(await lookup_recordings(self.client, codes), {})
        self.assertLessEqual(self.raw.get_data.await_count, 12)

    async def test_one_overflowing_code_never_fails_its_batch_mates(self):
        codes = tuple(f"JPABC24{i:05d}" for i in range(24))
        popular = codes[0]

        async def search(endpoint, query, limit):
            terms = query.split(" OR ")
            if f"isrc:{popular}" in terms:
                return dict(results(), count=101)
            return results(*(recording(t.removeprefix("isrc:"), id=t) for t in terms))

        self.raw.get_data.side_effect = search
        rows = await lookup_recordings(self.client, codes)
        self.assertNotIn(popular, rows)
        self.assertEqual(set(rows), set(codes[1:]))
        # The popular code cools down alone. Its former batch-mates stay cached.
        calls = self.raw.get_data.await_count
        again = await lookup_recordings(self.client, codes)
        self.assertEqual(set(again), set(codes[1:]))
        self.assertEqual(self.raw.get_data.await_count, calls)

    async def test_temporary_failure_cools_down_then_retries(self):
        self.raw.get_data.side_effect = [TimeoutError, TimeoutError, results(recording())]
        with patch.object(evidence, "monotonic", side_effect=[10, 11, 16, 16, 24, 27]):
            for _ in range(4):
                self.assertEqual(await lookup_recordings(self.client, (CODE,)), {})
            self.assertEqual(self.raw.get_data.await_count, 2)
            self.assertFalse(self.mass.cache.rows)
            self.assertEqual((await lookup_recordings(self.client, (CODE,)))[CODE], [recording()])

    async def test_detail_cooldown_does_not_hide_other_editions(self):
        self.raw.get_data.side_effect = [TimeoutError, {"id": "other"}]
        for _ in range(2):
            with self.assertRaises(TimeoutError):
                await self.client.get_data("release/one")
        self.assertEqual(await self.client.get_data("release/other"), {"id": "other"})
        self.assertEqual(self.raw.get_data.await_count, 2)

    async def test_cancelled_observer_and_unload(self):
        started = asyncio.Event()
        resume = asyncio.Event()

        async def hold(*args, **kwargs):
            started.set()
            await resume.wait()
            return results()

        self.raw.get_data.side_effect = hold
        first = asyncio.create_task(lookup_recordings(self.client, (CODE,)))
        await started.wait()
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        resume.set()
        self.assertEqual(await lookup_recordings(self.client, (CODE,)), {CODE: []})
        self.raw.get_data.assert_awaited_once()
        started.clear()
        resume.clear()
        next_read = asyncio.create_task(lookup_recordings(self.client, (OTHER,)))
        await started.wait()
        self.client.close()
        with self.assertRaises(asyncio.CancelledError):
            await next_read
        self.assertFalse(self.client._inflight)

    async def test_per_type_and_barcode_canonicalization(self):
        self.raw.get_data.side_effect = [
            {"urls": []},
            {"urls": []},
            {"offset": 0, "count": 1, "artists": [{"id": "ab", "name": "名前"}]},
            {"offset": 0, "count": 1, "releases": [release()]},
        ]
        await apple_relations(self.client, ("1", "2"), "artist")
        await apple_relations(self.client, ("1",), "artist")
        await apple_relations(self.client, ("1",), "album")
        self.assertEqual((await lookup_artists(self.client, ("ab", "cd")))["ab"]["name"], "名前")
        await lookup_releases(self.client, ("602475356509",), compact=True)
        self.assertEqual(
            await lookup_releases(self.client, ("00602475356509",), compact=True),
            {"00602475356509": [release()]},
        )
        self.assertEqual(self.raw.get_data.await_count, 4)
        # A GTIN-14-only search must not answer for the UPC/EAN variant search.
        self.raw.get_data.side_effect = [{"offset": 0, "count": 0, "releases": []}]
        self.assertEqual(
            await lookup_releases(self.client, ("602475356509",)), {"00602475356509": []}
        )
        self.assertIn("barcode:602475356509", self.raw.get_data.await_args.kwargs["query"])

    async def test_bounded_disk_cache_and_memory(self):
        with patch.object(evidence, "_SLOTS", 2), patch.object(evidence, "_CAPACITY", 2):
            for i in range(5):
                await lookup_recordings(self.client, (f"JPABC24{i:05d}",))
            self.assertEqual(len(self.mass.cache.rows), 2)
            self.assertEqual(len(self.client._values), 2)
            await lookup_recordings(self.new_client(), ("JPABC2400004", "JPABC2400003"))
            self.assertEqual(self.raw.get_data.await_count, 5)

    async def test_new_musicbrainz_link_is_seen_after_a_miss_expires(self):
        """MA's month-long get_data cache must not hide a link added on MusicBrainz."""
        link = {
            "urls": [
                {
                    "resource": "https://music.apple.com/jp/artist/1",
                    "relations": [
                        {"type": "streaming", "artist": {"id": "ab", "name": "鞘師里保"}}
                    ],
                }
            ]
        }
        self.raw.fetch_data = AsyncMock(side_effect=[{"urls": []}, link])
        now = evidence.time()
        self.assertEqual(await apple_relations(self.client, ("1",), "artist"), {"1": {}})
        with patch.object(evidence, "time", return_value=now + evidence._NEGATIVE_TTL - 1):
            self.assertEqual(await apple_relations(self.client, ("1",), "artist"), {"1": {}})
        with patch.object(evidence, "time", return_value=now + evidence._NEGATIVE_TTL + 1):
            found = await apple_relations(self.client, ("1",), "artist")
        self.assertEqual(found["1"]["ab"]["name"], "鞘師里保")
        self.assertEqual(self.raw.fetch_data.await_count, 2)
        self.raw.get_data.assert_not_awaited()

    async def test_new_musicbrainz_data_is_seen_after_a_miss_expires(self):
        """A recording or release added after the first look must not wait 30 days either."""
        barcode = "00602475356509"
        for lookup, key, empty, answer, title in (
            (lookup_recordings, CODE, results(), results(recording()), "夜明け"),
            (
                lookup_releases,
                barcode,
                {"offset": 0, "count": 0, "releases": []},
                {"offset": 0, "count": 1, "releases": [release()]},
                release()["title"],
            ),
        ):
            with self.subTest(lookup=lookup.__name__):
                self.raw.fetch_data = AsyncMock(side_effect=[empty, answer])
                client = self.new_client()
                now = evidence.time()
                self.assertEqual(await lookup(client, (key,)), {key: []})
                with patch.object(evidence, "time", return_value=now + evidence._NEGATIVE_TTL - 1):
                    self.assertEqual(await lookup(client, (key,)), {key: []})
                self.raw.fetch_data.assert_awaited_once()
                with patch.object(evidence, "time", return_value=now + evidence._NEGATIVE_TTL + 1):
                    found = await lookup(client, (key,))
                self.assertEqual([row["title"] for row in found[key]], [title])
        self.raw.get_data.assert_not_awaited()
