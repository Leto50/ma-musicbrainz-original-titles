"""Cross-view consistency, refresh, event ordering and isolation."""

import asyncio
import inspect
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from music_assistant.helpers.api import APICommandHandler
from music_assistant.models.player import Player as LivePlayer
from music_assistant.providers.musicbrainz_original_titles.catalog import CatalogDisplay
from music_assistant.providers.musicbrainz_original_titles.remasters import remaster_title
from music_assistant_models.auth import Scope
from music_assistant_models.enums import EventType, MediaType
from music_assistant_models.event import MassEvent
from music_assistant_models.media_items import (
    Artist,
    ItemMapping,
    Playlist,
    RecommendationFolder,
    SearchResults,
    UniqueList,
)
from music_assistant_models.player import DeviceInfo, Player, PlayerMedia, PlayerType
from music_assistant_models.player_queue import PlayerQueue
from music_assistant_models.queue_item import QueueItem
from test_tracks import artist, mapping, recording, results, track

PLAYLIST = "music/playlists/playlist_tracks"
HISTORY = "music/recently_played_items"
QUEUE = "player_queues/get"


class Socket:
    def __init__(self):
        self._authenticated_user = SimpleNamespace(player_filter=None)
        self._sendspin_player_id = None
        self.messages = []

    def _send_message_sync(self, message):
        self.messages.append(message)


def command(path, target):
    return APICommandHandler(
        command=path,
        target=target,
        signature=inspect.signature(target),
        type_hints={},
        required_scope=Scope.LIBRARY_READ,
    )


def queue(item):
    return PlayerQueue(
        queue_id="test",
        display_name="Test",
        active=True,
        available=True,
        items=1,
        current_item=QueueItem.from_media_item("test", item),
    )


class ViewTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.result = [track()]

        async def original():
            return self.result

        async def playlist():
            for item in self.result:
                yield item

        self.socket = Socket()
        clients = {self.socket}
        self.mass = SimpleNamespace(
            command_handlers={
                path: command(path, original)
                for path in (
                    HISTORY,
                    "music/browse",
                    "music/recommendations/items",
                    "music/search",
                    "music/artists/similar_artists",
                    "music/item_by_uri",
                    "music/tracks/track_versions",
                )
            },
            music=SimpleNamespace(
                artists=SimpleNamespace(get_library_items_by_prov_id=AsyncMock(return_value=[]))
            ),
            webserver=SimpleNamespace(clients=clients, register_websocket_client=clients.add),
            player_queues=SimpleNamespace(get_item=Mock()),
        )
        self.mass.command_handlers[PLAYLIST] = command(PLAYLIST, playlist)
        self.mass.command_handlers[QUEUE] = command(QUEUE, lambda: self.result)
        self.client = SimpleNamespace(
            get_data=AsyncMock(return_value=results(recording())), logger=Mock()
        )
        self.view = CatalogDisplay(self.mass, self.client, Mock())
        self.view.install()
        self.addCleanup(self.view.uninstall)

    def call(self, path):
        return self.mass.command_handlers[path].target()

    async def test_warm_results_are_rendered_once_without_preparing_lookups(self):
        item = track()
        self.result = [item]
        await self.call(HISTORY)
        self.view.prepare = AsyncMock()
        names = self.view.names
        names.render = Mock(wraps=names.render)
        self.assertEqual((await self.call(HISTORY))[0].name, "夜明け")
        self.assertEqual(sum(call.args[0] is item for call in names.render.call_args_list), 1)
        self.view.prepare.assert_not_awaited()
        self.client.get_data.assert_awaited_once()

    async def test_full_and_compact_items_share_one_lookup_in_both_orders(self):
        for compact_first in (True, False):
            self.view.names.catalog.clear()
            self.client.get_data.reset_mock()
            item = track()
            rows = [item, ItemMapping.from_item(item)]
            self.result = rows[::-1] if compact_first else rows
            self.assertEqual([x.name for x in await self.call(HISTORY)], ["夜明け", "夜明け"])
            self.client.get_data.assert_awaited_once()

    async def test_nested_search_never_requests_missing_names(self):
        self.result = {"nested": SearchResults(tracks=[track()])}
        self.assertIs(await self.call(HISTORY), self.result)
        self.client.get_data.assert_not_called()

    async def test_future_read_registration_replacement_and_removal(self):
        registry = self.mass.command_handlers
        path = "future/anything"
        for scope in (Scope.LIBRARY_READ, Scope.PLAYERS_READ, Scope.QUEUES_READ):
            raw = track()
            nested = {"page": ([raw],), "text": "Dawn"}
            original = replace(
                command(path, lambda value=nested: value), required_scope=scope, alias=True
            )
            registry[path] = original
            handler = registry.get(path)
            self.assertIsNot(handler, original)
            self.assertTrue(handler.alias)
            self.assertEqual(handler.required_scope, scope)
            shown = await handler.target()
            self.assertEqual(shown["page"][0][0].name, "夜明け")
            self.assertEqual(shown["text"], "Dawn")
            self.assertEqual(raw.name, "Dawn")
            registry.pop(path)
            self.assertNotIn(path, registry)
        self.client.get_data.assert_awaited_once()
        registry[path] = command(path, lambda: track())
        first = registry[path]
        replacement = command(path, lambda: "unchanged")
        registry[path] = replacement
        self.assertIsNot(registry[path], first)
        self.assertEqual(await self.call(path), "unchanged")
        self.view.uninstall()
        self.assertIs(self.mass.command_handlers[path], replacement)

    async def test_other_scopes_and_unauthenticated_commands_are_untouched(self):
        path = "future/mutate"
        for scope in (
            Scope.LIBRARY_WRITE,
            Scope.QUEUES_CONTROL,
            Scope.PLAYERS_CONTROL,
            Scope.CONFIG_CORE_READ,
            None,
            Scope.LIBRARY_READ,
        ):
            handler = replace(
                command(path, lambda: track()),
                required_scope=scope,
                authenticated=scope != Scope.LIBRARY_READ,
            )
            self.mass.command_handlers[path] = handler
            self.assertIs(self.mass.command_handlers.get(path), handler)
        self.client.get_data.assert_not_called()

    async def test_artist_station_in_recommendations_sources_and_search(self):
        station = Playlist(
            provider="apple_music--1",
            item_id="ra.42",
            name="Example et autres artistes",
            is_dynamic=True,
            provider_mappings={mapping("ra.42")},
        )
        self.view.names.library[("apple_music", MediaType.ARTIST, "42")] = "テスト"
        folder = RecommendationFolder(
            item_id="top", provider="apple_music", name="Top", items=UniqueList([station])
        )
        ref = ItemMapping.from_item(station)
        self.result = [
            folder,
            replace(queue(track()), sources=[ref]),
            SearchResults(playlists=[station]),
        ]
        self.view.names.library[("apple_music", MediaType.TRACK, "2")] = "夜明け"
        home, current, results = await self.call(HISTORY)
        for shown in (home.items[0], current.sources[0], results.playlists[0]):
            self.assertEqual(shown.name, "テスト et autres artistes")
            self.assertEqual(shown.uri, station.uri)
        self.assertTrue(home.items[0].is_dynamic)
        self.assertEqual(station.name, "Example et autres artistes")
        self.assertEqual(ref.name, station.name)
        self.client.get_data.assert_not_called()
        for other in (
            replace(station, is_editable=True),
            replace(station, is_dynamic=False),
            replace(station, name="Example"),
            replace(station, item_id="pl.42"),
            replace(station, provider_mappings={mapping("ra.1")}),
            replace(ref, provider="other"),
            replace(ref, media_type=MediaType.ALBUM),
        ):
            self.assertIs(self.view.names.render(other), other)

    async def test_station_uses_unique_artist_relation_once(self):
        ref = ItemMapping(
            item_id="ra.42",
            media_type=MediaType.PLAYLIST,
            provider="apple_music",
            name="Example & More",
        )
        link = {"type": "streaming", "artist": {"id": "a", "country": "JP", "name": "桜"}}
        self.client.get_data.return_value = {
            "urls": [{"resource": "https://music.apple.com/fr/artist/42", "relations": [link]}]
        }
        page = SearchResults(playlists=[ref])
        self.mass.command_handlers["future/find"] = command("future/find", lambda: page)
        self.assertIs(await self.call("future/find"), page)
        self.client.get_data.assert_not_called()
        self.assertEqual((await self.view.format(ref)).name, "桜 & More")
        self.assertEqual((await self.call("future/find")).playlists[0].name, "桜 & More")
        self.client.get_data.assert_awaited_once()

    async def test_media_events_outside_playback_reuse_names_only(self):
        event = MassEvent(EventType.MEDIA_ITEM_UPDATED, "test", track())
        self.socket._send_message_sync(event)
        self.assertIs(self.socket.messages[-1], event)
        self.view.names.library[("apple_music", MediaType.TRACK, "2")] = "夜明け"
        self.socket._send_message_sync(event)
        self.assertEqual(self.socket.messages[-1].data.name, "夜明け")
        self.assertEqual(event.data.name, "Dawn")
        self.assertFalse(self.view.live.tasks)
        self.client.get_data.assert_not_called()

    async def test_unrelated_stream_is_never_read_ahead(self):
        first = object()

        async def original():
            yield first
            raise RuntimeError("original failure")

        path = "future/stream"
        self.mass.command_handlers[path] = command(path, original)
        stream = self.call(path)
        self.assertIs(await anext(stream), first)
        with self.assertRaisesRegex(RuntimeError, "original failure"):
            await anext(stream)
        self.client.get_data.assert_not_called()

    async def test_playlist_pages_and_repeated_items_stay_in_order(self):
        self.result = [track(str(i)) for i in range(1, 105)] + [track("2")]
        stream = self.call(PLAYLIST)
        self.assertTrue(inspect.isasyncgen(stream))
        rows = [t async for t in stream]
        self.assertEqual([x.uri for x in rows], [x.uri for x in self.result])
        self.assertTrue(all(x.name == "夜明け" and x.artist_str == "テスト" for x in rows))
        self.assertTrue(all(x.name == "Dawn" for x in self.result))

    async def test_search_display_reuses_labels_without_network_or_reordering(self):
        t = track()
        self.result = SearchResults(tracks=[t, track("3")])
        self.assertIs(await self.call("music/search"), self.result)
        self.client.get_data.assert_not_called()
        await self.view.format(t)
        shown = await self.call("music/search")
        self.assertEqual([x.name for x in shown.tracks], ["夜明け", "Dawn"])
        self.assertEqual(self.result.tracks[0].name, "Dawn")
        self.client.get_data.assert_awaited_once()

    async def test_nested_recommendations_and_compact_history(self):
        raw = track()
        folder = RecommendationFolder(
            item_id="top", provider="apple_music", name="Top", items=UniqueList([raw])
        )
        self.result = UniqueList([folder])
        shown = await self.call("music/recommendations/items")
        self.assertIsInstance(shown, UniqueList)
        self.assertEqual(shown[0].items[0].name, "夜明け")
        self.assertEqual(folder.items[0].name, "Dawn")
        self.result = [ItemMapping.from_item(raw)]
        for path in (HISTORY, "music/browse", "music/tracks/track_versions"):
            self.assertEqual((await self.call(path))[0].name, "夜明け")
        self.client.get_data.assert_awaited_once()

    async def test_no_collisions_across_services_types_or_library_ids(self):
        self.view.names.library[("apple_music", MediaType.TRACK, "2")] = "朝"
        self.view.names.library[("library", MediaType.TRACK, "2")] = "夕方"
        raw = ItemMapping.from_item(track())
        self.result = [
            raw,
            replace(raw, provider="other"),
            replace(raw, provider="library"),
            replace(raw, media_type=MediaType.ALBUM, provider="other"),
        ]
        shown = await self.call(HISTORY)
        self.assertEqual([x.name for x in shown], ["朝", "Dawn", "夕方", "Dawn"])
        self.client.get_data.assert_not_called()

    async def test_compact_album_title_does_not_hide_unresolved_artist_credit(self):
        self.view.names.remember(("apple_music", MediaType.TRACK, "2"), "夜明け")
        self.result = track()
        self.result.artists = UniqueList([artist("Example")])
        self.result.album = ItemMapping(
            item_id="First", name="First", media_type=MediaType.ALBUM, provider="apple_music--1"
        )
        self.result.provider_mappings = {
            mapping("2", "https://music.apple.com/fr/album/first/9?i=2")
        }
        self.view.names.library[("apple_music", MediaType.ALBUM, "9")] = "最初"
        shown = await self.call("music/item_by_uri")
        self.assertEqual(
            (shown.name, shown.artist_str, shown.album.name), ("夜明け", "テスト", "最初")
        )
        self.assertEqual(self.result.album.name, "First")

    async def test_artist_link_must_be_unique(self):
        self.result = [
            Artist(
                item_id="42", provider="apple_music", name="Example", provider_mappings={mapping()}
            )
        ]
        link = {"type": "streaming", "artist": {"id": "a", "country": "JP", "name": "桜"}}
        self.client.get_data.return_value = {
            "urls": [{"resource": "https://music.apple.com/fr/artist/42", "relations": [link]}]
        }
        self.assertEqual((await self.call("music/artists/similar_artists"))[0].name, "桜")
        self.view.names.catalog.clear()
        self.client.get_data.return_value["urls"][0]["relations"].append(
            {**link, "artist": {**link["artist"], "id": "b"}}
        )
        self.assertEqual((await self.call("music/artists/similar_artists"))[0].name, "Example")

    async def test_queue_and_player_are_display_only(self):
        self.result = queue(track())
        q = await self.call(QUEUE)
        self.assertEqual(q.current_item.name, "テスト - 夜明け (Live)")
        self.assertEqual(q.current_item.queue_item_id, self.result.current_item.queue_item_id)
        self.assertEqual(self.result.current_item.name, "Example - Dawn (Live)")
        self.mass.player_queues.get_item.return_value = self.result.current_item
        player = Player(
            player_id="test",
            provider="test",
            type=PlayerType.PLAYER,
            name="Player",
            available=True,
            device_info=DeviceInfo(),
            current_media=PlayerMedia(
                uri="source",
                source_id="test",
                queue_item_id=q.current_item.queue_item_id,
                title="Dawn",
                artist="Example",
            ),
        )
        shown = self.view.names.render(player)
        self.assertEqual(shown.current_media.title, "夜明け")
        self.assertEqual(player.current_media.title, "Dawn")
        self.assertEqual(shown.current_media.uri, "source")

    async def test_live_player_controller_does_not_restore_romanized_credits(self):
        # The controller sends a state snapshot on connect but later sends
        # the player itself. The track title may already be Japanese.
        item = replace(track(), name="夜明け")
        current = queue(item).current_item
        self.mass.player_queues.get_item.return_value = current
        live = LivePlayer.__new__(LivePlayer)
        live._state = Player(
            player_id="test",
            provider="test",
            type=PlayerType.PLAYER,
            name="Player",
            available=True,
            device_info=DeviceInfo(),
            current_media=PlayerMedia(
                uri=item.uri,
                source_id="test",
                queue_item_id=current.queue_item_id,
                title="夜明け (Live)",
                artist="Example",
                album="First Light",
                album_artist="Example",
                elapsed_time=42,
            ),
        )
        event = MassEvent(EventType.PLAYER_UPDATED, "test", live)
        self.socket._send_message_sync(event)
        await asyncio.gather(*self.view.live.tasks.values())
        self.assertEqual(len(self.socket.messages), 2)
        for obj in (live.state, live):
            self.socket._send_message_sync(replace(event, data=obj))
        for message in self.socket.messages[1:]:
            media = message.data.current_media
            self.assertEqual(
                (media.title, media.artist, media.album_artist),
                ("夜明け (Live)", "テスト", "テスト"),
            )
            self.assertEqual((media.album, media.elapsed_time), ("First Light", 42))
        self.assertEqual(live.state.current_media.artist, "Example")
        self.assertEqual(current.media_item.artist_str, "Example")
        self.client.get_data.assert_awaited_once()

    async def test_live_events_keep_time_updates_and_unload_cleanly(self):
        new = Socket()
        self.mass.webserver.register_websocket_client(new)
        event = MassEvent(EventType.QUEUE_UPDATED, "test", queue(track()))
        tick = MassEvent(EventType.QUEUE_TIME_UPDATED, "test", 3)
        new._send_message_sync(event)
        self.assertIs(new.messages[0], event)
        await asyncio.gather(*self.view.live.tasks.values())
        self.assertEqual(new.messages[1].data.current_item.name, "テスト - 夜明け (Live)")
        self.socket._send_message_sync(event)
        self.assertEqual(self.socket.messages[0].data.current_item.name, "テスト - 夜明け (Live)")
        new._send_message_sync(tick)
        self.assertIs(new.messages[-1], tick)
        self.view.uninstall()
        for client in (self.socket, new):
            client._send_message_sync(event)
            self.assertIs(client.messages[-1], event)

    async def test_no_stale_notification_after_skip_or_access_change(self):
        event = MassEvent(EventType.QUEUE_UPDATED, "test", queue(track()))
        stop = replace(event, data=replace(event.data, current_item=None))
        self.socket._send_message_sync(event)
        self.socket._send_message_sync(stop)
        await asyncio.sleep(0)
        self.assertEqual(len(self.socket.messages), 2)
        self.socket._send_message_sync(event)
        self.socket._authenticated_user.player_filter = ["other"]
        await asyncio.gather(*self.view.live.tasks.values())
        self.assertEqual(len(self.socket.messages), 3)

    async def test_remaster_requires_same_recording_and_transliterated_title(self):
        t = replace(
            track(),
            version="2017 Remaster",
            name="Yoake",
            album=ItemMapping(
                item_id="9", provider="apple_music", media_type=MediaType.ALBUM, name="First"
            ),
        )
        official = {
            "id": "ed",
            "status": "Official",
            "title": "First",
            "release-group": {"id": "rg"},
            "artist-credit": [{"name": "Example", "artist": {"id": "band"}}],
        }
        row = {"position": 2, "title": "Yoake", "length": 193000, "recording": recording()}
        for name, rid, expected in [
            ("Yoake", "recording", True),
            ("Different", "recording", False),
            ("Yoake", "different", False),
        ]:
            releases = [
                {**official, "media": [{"position": 1, "tracks": [row]}]},
                {
                    "id": "trans",
                    "status": "Pseudo-Release",
                    "media": [
                        {
                            "position": 1,
                            "tracks": [{**row, "title": name, "recording": recording(id=rid)}],
                        }
                    ],
                },
            ]
            self.client.get_data.side_effect = [
                {"offset": 0, "count": 1, "releases": [official]},
                {"release-count": 2, "releases": releases},
            ]
            self.assertEqual(bool(await remaster_title(self.client, t)), expected)

    async def test_related_albums_share_the_missing_isrc_request(self):
        from music_assistant.providers.musicbrainz_original_titles.lookups import AlbumLinks

        cache = AlbumLinks(self.client, ["1", "2"])
        self.client.get_data.return_value = {
            "urls": [
                {
                    "resource": "https://music.apple.com/fr/album/2",
                    "relations": [{"type": "streaming", "release": {"id": "a", "title": "朝"}}],
                }
            ]
        }
        self.assertEqual(await cache.get(("1",)), {})
        self.assertEqual((await cache.get(("2",)))["2"]["a"]["title"], "朝")
        self.client.get_data.assert_awaited_once()

    async def test_text_only_library_album_requires_matching_apple_links(self):
        def row(track_id, album_id):
            return {
                "item_id": 3,
                "provider_item_id": track_id,
                "url": f"https://music.apple.com/fr/album/first/{album_id}?i={track_id}",
            }

        for a, b, expected in [("42", "42", "朝"), ("42", "43", "First")]:
            self.mass.music.database = SimpleNamespace(
                get_rows_from_query=AsyncMock(
                    side_effect=[
                        [],
                        [{"item_id": 7, "provider_item_id": "42", "name": "朝"}],
                        [],
                        [row("8", a), row("9", b)],
                    ]
                )
            )
            await self.view.names.refresh_library()
            item = ItemMapping(
                item_id="3", name="First", provider="library", media_type=MediaType.ALBUM
            )
            self.assertEqual(self.view.names.render(item).name, expected)

    async def test_registration_never_yields_to_dependency_reload(self):
        from music_assistant.providers.musicbrainz_original_titles import MusicBrainzOriginalTitles

        database = SimpleNamespace(get_rows_from_query=AsyncMock(return_value=[]))
        mass = SimpleNamespace(
            command_handlers={}, music=SimpleNamespace(database=database), subscribe=Mock()
        )
        plugin = SimpleNamespace(mass=mass, logger=Mock(), _schedule=Mock())
        await MusicBrainzOriginalTitles.loaded_in_mass(plugin)
        database.get_rows_from_query.assert_not_awaited()
        plugin._schedule.assert_called_once()
        plugin._catalog.uninstall()
