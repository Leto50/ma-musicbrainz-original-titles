"""Regression checks for fast reads, delayed metadata and multi-client playback."""

import asyncio
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from music_assistant.helpers import throttle_retry
from music_assistant.providers.musicbrainz_original_titles.catalog import CatalogDisplay
from music_assistant.providers.musicbrainz_original_titles.presentation import media_key
from music_assistant.providers.musicbrainz_original_titles.work import MAX_JOBS, WORKERS
from music_assistant_models.enums import EventType
from music_assistant_models.event import MassEvent
from music_assistant_models.enums import ExternalID
from music_assistant_models.media_items import Album, Artist, ItemMapping, UniqueList
from test_tracks import artist, mapping, recording, results, track
from test_views import Socket, queue


class WorkTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        sockets = {Socket() for _ in range(4)}
        self.sockets = sockets
        self.mass = SimpleNamespace(
            command_handlers={},
            music=SimpleNamespace(
                artists=SimpleNamespace(get_library_items_by_prov_id=AsyncMock(return_value=[]))
            ),
            webserver=SimpleNamespace(clients=sockets, register_websocket_client=sockets.add),
            get_provider=Mock(
                return_value=SimpleNamespace(domain="apple_music", instance_id="apple_music--1")
            ),
            cache=SimpleNamespace(get=AsyncMock(return_value=None)),
        )
        self.started = asyncio.Event()
        self.release = asyncio.Event()

        async def slow(*args, **kwargs):
            self.started.set()
            await self.release.wait()
            return results(recording())

        self.client = SimpleNamespace(get_data=AsyncMock(side_effect=slow), logger=Mock())
        self.view = CatalogDisplay(self.mass, self.client, Mock())
        self.view.install()
        self.addCleanup(self.view.uninstall)

    async def idle(self):
        async with asyncio.timeout(2):
            while self.view.work.jobs:
                await asyncio.wait(set(self.view.work.jobs.values()))

    async def test_timeout_and_disconnect_do_not_cancel_background_enrichment(self):
        row = track()
        reader = asyncio.create_task(self.view.format(row))
        await asyncio.wait_for(self.started.wait(), 1)
        self.assertIs(await asyncio.wait_for(self.view.format(row, budget=0.005), 0.3), row)
        reader.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await reader
        self.release.set()
        await self.idle()
        self.assertEqual((await self.view.format(row)).name, "夜明け")
        self.client.get_data.assert_awaited_once()

    async def test_reads_never_wait_again_for_a_lookup_already_in_flight(self):
        row = track()
        loop = asyncio.get_running_loop()
        start = loop.time()
        self.assertIs(await self.view.format(row), row)
        self.assertGreaterEqual(loop.time() - start, 0.09)
        start = loop.time()
        for _ in range(5):
            self.assertIs(await self.view.format(row), row)
        self.assertLess(loop.time() - start, 0.05)
        self.release.set()
        await self.idle()
        self.assertEqual((await self.view.format(row)).name, "夜明け")
        self.client.get_data.assert_awaited_once()

    async def test_slow_editions_never_hide_labels_known_without_musicbrainz(self):
        albums = [
            Album(
                provider="apple_music",
                item_id=str(key),
                name=f"Album {key}",
                provider_mappings={mapping(str(key))},
                artists=UniqueList([artist("77", "Anri")]),
                external_ids={(ExternalID.BARCODE, f"49880024{key:05d}")},
            )
            for key in range(1, 4)
        ]
        local = Artist(
            name="杏里", sort_name="Anri", item_id="5", provider="library", provider_mappings=set()
        )
        self.mass.music.artists.get_library_item_by_prov_id = AsyncMock(return_value=local)
        self.mass.music.artists.get_library_artist_albums = AsyncMock(return_value=[])
        self.assertIs(await self.view.format(albums, "77", budget=0), albums)
        await asyncio.wait_for(self.started.wait(), 1)
        # The edition lookup is still running, and may outlast the job.
        shown = await self.view.format(albums, "77", budget=0)
        self.assertEqual([a.artists[0].name for a in shown], ["杏里"] * 3)
        self.assertEqual([a.name for a in shown], [a.name for a in albums])
        self.assertTrue(self.view.work.jobs)
        self.view.uninstall()
        # Cancelling the lookup must not turn the unchanged titles into misses.
        self.assertFalse(any(self.view.names.known(("apple_music", a.media_type, a.item_id), full=True) for a in albums))

    async def test_large_page_has_one_budget_and_preserves_every_row(self):
        rows = [track(str(index)) for index in range(1, 501)]
        output = await asyncio.wait_for(self.view.format(rows), 0.6)
        self.assertIs(output, rows)
        self.assertEqual(len(self.view.work.jobs), 6)
        self.release.set()
        await self.idle()
        shown = await self.view.format(rows)
        self.assertEqual([x.uri for x in shown], [x.uri for x in rows])
        self.assertTrue(all(x.name == "夜明け" for x in shown))

    async def test_queue_is_bounded_and_playback_can_start_while_browsing(self):
        for i in range(1, MAX_JOBS + 10):
            await self.view.format(track(str(i)), budget=0)
        work = self.view.work
        self.assertEqual(len(work.jobs), MAX_JOBS)
        self.assertEqual(len(work.workers), WORKERS)
        live = track("999")
        work.submit({media_key(live): live}, live=True)
        self.assertEqual(len(work.workers), WORKERS + 1)
        waiting = list(work.jobs.values())
        tasks = list(work.workers)
        self.view.uninstall()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.assertTrue(all(f.cancelled() for f in waiting))
        self.assertFalse(work.jobs)
        self.assertFalse(work.submit({media_key(live): live}))

    async def test_simultaneous_playback_keeps_only_latest_authorized_event(self):
        q = queue(track())
        event = MassEvent(EventType.QUEUE_UPDATED, "test", q)
        for i in range(5):
            for socket in self.sockets:
                socket._send_message_sync(replace(event, data=replace(q, items=i + 1)))
            await asyncio.sleep(0)
        self.assertEqual(len(self.view.live.tasks), 4)
        self.assertEqual(len(self.view.work.jobs), 1)
        removed, filtered, *remaining = list(self.sockets)
        self.sockets.remove(removed)
        filtered._authenticated_user.player_filter = ["other"]
        self.release.set()
        await asyncio.gather(*self.view.live.tasks.values())
        self.client.get_data.assert_awaited_once()
        self.assertEqual(len(removed.messages), 5)
        self.assertEqual(len(filtered.messages), 5)
        for socket in remaining:
            self.assertEqual(len(socket.messages), 6)
            self.assertEqual(socket.messages[-1].data.items, 5)
            self.assertIn("夜明け", socket.messages[-1].data.current_item.name)

    async def test_history_misses_are_short_lived_and_never_hide_complete_tracks(self):
        row = track()
        ref = ItemMapping.from_item(row)
        self.assertIs(await self.view.format(ref), ref)
        self.assertIs(await self.view.format(ref), ref)
        self.mass.cache.get.assert_awaited_once()
        self.client.get_data.assert_not_awaited()
        self.release.set()
        self.assertEqual((await self.view.format(row)).name, "夜明け")
        self.assertEqual((await self.view.format(ref)).name, "夜明け")

    async def test_bad_input_and_timeouts_do_not_poison_next_read(self):
        row = track()
        await self.view.format(replace(row, external_ids=set()))
        self.assertFalse(self.view.names.known(media_key(row)))
        self.client.get_data.assert_not_awaited()
        # MusicBrainz can list the recording only after the release.
        self.client.get_data.side_effect = None
        self.client.get_data.return_value = results()
        await self.view.format(replace(row, duration=0))
        self.client.get_data.assert_awaited_once()
        self.assertFalse(self.view.names.known(media_key(row)))
        self.client.get_data.side_effect = TimeoutError()
        await self.view.format(row)
        self.assertFalse(self.view.names.known(media_key(row)))
        self.client.get_data.side_effect = None
        self.client.get_data.return_value = results(recording())
        self.assertEqual((await self.view.format(row)).name, "夜明け")

    async def test_positive_credit_cannot_extend_a_negative_or_failed_title(self):
        item = track()
        key = media_key(item)
        uri = item.artists[0].uri
        names = self.view.names
        names.saved[key] = []
        self.assertFalse(names.known(key))
        with patch("music_assistant.providers.musicbrainz_original_titles.presentation.monotonic") as clock:
            clock.return_value = 10
            names.remember(key, None, {uri: "テスト"}, verified=False)
            self.assertFalse(names.known(key))
            self.assertEqual(names.render(item).artist_str, "テスト")
            names.remember(key, None, {uri: None})
            self.assertTrue(names.known(key))
            clock.return_value += 601
            self.assertFalse(names.known(key))
            self.assertEqual(names.render(item).artist_str, "テスト")
            names.remember(key, "夜明け")
            clock.return_value += 3000
            self.assertTrue(names.known(key))
            self.assertEqual(names.render(item).artist_str, "Example")

    async def test_already_localized_result_does_no_work(self):
        row = replace(track(), name="桜")
        self.view.names.library[media_key(row.artists[0])] = "テスト"
        shown = await self.view.format(row)
        self.assertEqual(shown.artist_str, "テスト")
        self.assertFalse(self.view.work.jobs)
        self.client.get_data.assert_not_awaited()

    @unittest.skipUnless(hasattr(throttle_retry, "RequestPriority"), "Needs MA 2.11")
    async def test_jobs_use_their_own_priority_not_the_callers(self):
        priority = throttle_retry.RequestPriority
        for live, caller, expected in (
            (True, priority.LOW, priority.HIGH),
            (False, priority.LOW, priority.NORMAL),
        ):
            with self.subTest(live=live):
                seen = []

                async def prepare(rows, artist_id, seen=seen):
                    seen.append(throttle_retry.current_priority())

                self.view.prepare = prepare
                row = track()
                with throttle_retry.request_priority(caller):
                    jobs = self.view.work.submit({media_key(row): row}, live=live)
                    self.assertEqual(throttle_retry.current_priority(), caller)
                await asyncio.wait(jobs)
                self.assertEqual(seen, [expected])
