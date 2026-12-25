"""Albums opened before their release, checked against Music Assistant's real cache."""

import asyncio
import inspect
import tempfile
import unittest
from contextvars import ContextVar
from dataclasses import replace
from functools import partial
from time import monotonic
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from music_assistant.controllers.cache import CacheController, use_cache
from music_assistant.helpers.api import APICommandHandler
from music_assistant.mass import MusicAssistant
from music_assistant.providers.musicbrainz_original_titles import catalog, presentation, releases
from music_assistant.providers.musicbrainz_original_titles.catalog import CatalogDisplay
from music_assistant_models.auth import Scope
from music_assistant_models.enums import MediaType
from music_assistant_models.errors import MediaNotFoundError, ResourceTemporarilyUnavailable
from music_assistant_models.media_items import ItemMapping, Track
from test_tracks import COMMAND, mapping, recording, results, track

try:
    from music_assistant.controllers.music.constants import CACHE_CATEGORY_LISTINGS
    from music_assistant.controllers.music.listing_cache import Listing, cached_listing
    from music_assistant_models.enums import ListingType
except ImportError:  # Music Assistant 2.10 only has the provider's own cache.
    cached_listing = None

ACCOUNT = "apple_music--1"
ALBUM = ("91", ACCOUNT)
SAVED = ("5", "library")
OTHER_LIST = "music/playlists/playlist_tracks"
USER: ContextVar[str] = ContextVar("user", default="")


def released(album="91"):
    """MA names the service on a track. Only its mapping names the account."""
    row = track()
    url = f"https://music.apple.com/fr/album/dawn/{album}?i={row.item_id}"
    return replace(row, provider_mappings={mapping(row.item_id, url)})


def early(row):
    """The same track as Apple Music lists it before the release."""
    mappings = {replace(m, available=False) for m in row.provider_mappings}
    return replace(row, duration=0, provider_mappings=mappings)


class Apple:
    """A streaming provider with the cache settings of MA's Apple Music provider."""

    domain = "apple_music"
    instance_id = ACCOUNT

    def __init__(self, mass):
        self.mass = mass
        self.rows = [early(released())]
        self.requests = 0
        self.answer = AsyncMock()

    @use_cache(allow_expired_cache=True)
    async def get_album_tracks(self, prov_album_id: str) -> list[Track]:
        self.requests += 1
        await self.answer()
        return self.rows


class Albums:
    """List an album like MA's controller, including what it does when a source fails."""

    def __init__(self, mass, apple):
        self.mass = mass
        self.apple = apple
        self.saved = []
        self.reads = 0
        self.gone = False  # MA marked the saved album as unavailable on Apple Music.

    async def assemble(self, item_id: str, provider: str) -> tuple[list[Track], bool]:
        saved = provider == "library"
        try:
            album_id = "91" if saved else item_id
            rows = [] if self.gone else await self.apple.get_album_tracks(album_id)
        except (MediaNotFoundError, ResourceTemporarilyUnavailable) as error:
            if not saved:
                raise
            self.gone = isinstance(error, MediaNotFoundError)
            return self.saved, False
        album = ItemMapping(
            media_type=MediaType.ALBUM,
            item_id=item_id,
            provider=provider.partition("--")[0],
            name="Album",
        )
        rows = [replace(row, album=album) for row in rows]
        return [*self.saved, *rows] if saved else rows, True

    async def tracks(
        self, item_id: str, provider_instance_id_or_domain: str, search: str | None = None
    ) -> list[Track]:
        self.reads += 1

        async def listing():
            return Listing(*await self.assemble(item_id, provider_instance_id_or_domain))

        if cached_listing is None:
            rows, _ = await self.assemble(item_id, provider_instance_id_or_domain)
        else:
            uri = f"{provider_instance_id_or_domain}://album/{item_id}"
            rows = await cached_listing(
                self.mass, ListingType.ALBUM_TRACKS, uri, listing, item_type=Track
            )
        return [replace(row, favorite=USER.get() == "fan") for row in rows]


class ReleaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.mass = mass = SimpleNamespace(
            loop=asyncio.get_running_loop(),
            cache_path=folder.name,
            config=Mock(get_raw_core_config_value=Mock(return_value="GLOBAL")),
            verify_event_loop_thread=Mock(),
            _tracked_tasks={},
        )
        mass.create_task = partial(MusicAssistant.create_task, mass)
        mass.cache = CacheController(mass)
        await mass.cache._setup_database()
        self.addAsyncCleanup(mass.cache.close)
        self.apple = Apple(mass)
        self.albums = Albums(mass, self.apple)
        self.providers = {ACCOUNT: self.apple, "apple_music": self.apple}
        mass.get_provider = self.providers.get
        mass.music = SimpleNamespace(
            albums=self.albums,
            artists=SimpleNamespace(get_library_items_by_prov_id=AsyncMock(return_value=[])),
        )
        mass.command_handlers = {COMMAND: self.handler(COMMAND, self.albums.tracks)}
        self.client = SimpleNamespace(
            get_data=AsyncMock(return_value=results(recording())), logger=Mock()
        )
        self.view = CatalogDisplay(mass, self.client, Mock())
        self.view.install()
        self.addCleanup(self.view.uninstall)
        self.page = mass.command_handlers[COMMAND].target

    def handler(self, command, target):
        return APICommandHandler(
            command=command,
            target=target,
            signature=inspect.signature(target),
            type_hints={},
            required_scope=Scope.LIBRARY_READ,
        )

    async def settle(self):
        """Let MA finish writing to its cache."""
        while tasks := [*self.mass._tracked_tasks.values()]:
            await asyncio.wait(tasks)
            await asyncio.sleep(0)

    async def open_early(self, *album):
        """Fill MA's caches before the release, without the plugin."""
        await self.albums.tracks(*(album or ALBUM))
        await self.settle()

    async def shown(self, *args, **kwargs):
        rows = await self.page(*(args or ALBUM), **kwargs)
        return [(row.name, row.duration, row.available) for row in rows]

    def slow_names(self, seconds):
        async def answer(entity, **kwargs):
            await asyncio.sleep(seconds)
            return results(recording())

        self.client.get_data.side_effect = answer

    def later(self, seconds):
        return patch.object(releases, "monotonic", return_value=monotonic() + seconds)

    async def test_album_opened_before_its_release_repairs_itself(self):
        self.assertEqual(await self.shown(), [("夜明け", 0, False)])
        await self.settle()
        self.apple.rows = [released()]
        # Without the plugin, MA goes on serving the early list for 30 days.
        (kept,) = await self.albums.tracks(*ALBUM)
        self.assertEqual((kept.duration, kept.available), (0, False))
        with self.later(3601):
            self.assertEqual(await self.shown(), [("夜明け", 193, True)])
        # Playback reads MA's copy, not the plugin's. It must hold the released tracks.
        (kept,) = await self.albums.tracks(*ALBUM)
        self.assertEqual((kept.name, kept.duration, kept.available), ("Dawn", 193, True))
        requests = self.apple.requests
        await self.shown()
        self.assertEqual(self.apple.requests, requests)

    async def test_early_copy_from_a_previous_run_is_repaired_on_the_first_view(self):
        await self.open_early()
        self.apple.rows = [released()]
        # Longer than a page may wait for a name, shorter than the reload.
        self.slow_names(0.15)
        self.apple.answer.side_effect = partial(asyncio.sleep, 0.2)
        store = self.mass.cache.set

        async def slow_store(*args, **kwargs):
            await asyncio.sleep(0.1)
            await store(*args, **kwargs)

        self.mass.cache.set = slow_store
        self.assertEqual(await self.shown(), [("夜明け", 193, True)])
        self.assertEqual(self.apple.requests, 2)
        searches = [c.args for c in self.client.get_data.await_args_list]
        self.assertEqual(searches.count(("recording",)), 1)

    async def test_unreleased_album_is_asked_again_at_most_once_an_hour(self):
        await self.shown()
        self.assertEqual(self.apple.requests, 2)  # The first read and its only reload.
        reads = self.albums.reads
        await self.shown()
        await self.shown(search="dawn")
        self.assertEqual(self.apple.requests, 2)
        # Without a new list, a page is never read twice. That can be slow for MA.
        self.assertEqual(self.albums.reads, reads + 2)
        self.apple.rows = [early(released("92"))]
        await self.shown("92", ACCOUNT)
        self.assertEqual(self.apple.requests, 4)
        with self.later(3601):
            await self.shown("92", ACCOUNT)
            await self.shown("92", ACCOUNT)
            self.assertEqual(self.apple.requests, 5)
            self.assertEqual(len(self.view.reloads.due), 1)

    async def test_slow_answer_never_holds_the_page_and_serves_the_next_view(self):
        await self.open_early()
        self.apple.rows = [released()]
        answered = asyncio.Event()
        self.apple.answer.side_effect = answered.wait
        with patch.object(releases, "RELOAD_WAIT", 0.01):
            async with asyncio.timeout(10):
                self.assertEqual(await self.shown(), [("夜明け", 0, False)])
                if cached_listing:
                    # Nor does it hold a reader that finds MA's short-lived listing expired.
                    await self.mass.cache.delete(None, category=CACHE_CATEGORY_LISTINGS)
                self.assertEqual(await self.shown(), [("夜明け", 0, False)])
        answered.set()
        await asyncio.wait(set(self.view.reloads.tasks.values()))
        self.assertEqual(await self.shown(), [("夜明け", 193, True)])
        self.assertEqual(self.apple.requests, 2)

    async def test_failed_reload_keeps_the_page_and_is_tried_again_after_a_minute(self):
        await self.open_early()
        errors = (ResourceTemporarilyUnavailable("Busy"), TimeoutError(), KeyError("data"))
        for minutes, error in enumerate(errors):
            with self.subTest(error=type(error).__name__), self.later(minutes * 61):
                self.apple.answer.side_effect = error
                for _ in range(3):
                    self.assertEqual(await self.shown(), [("夜明け", 0, False)])
                self.assertEqual(self.apple.requests, minutes + 2)
        self.apple.answer.side_effect = None
        self.apple.rows = [released()]
        self.providers.clear()  # The account is being reloaded.
        with self.later(len(errors) * 61):
            self.assertEqual(await self.shown(), [("夜明け", 0, False)])
        self.view.logger.warning.assert_called_once()  # Only for the unexpected error.
        self.providers[ACCOUNT] = self.apple
        with self.later(len(errors) * 61 + 61):
            self.assertEqual(await self.shown(), [("夜明け", 193, True)])

    async def test_failed_reload_never_costs_a_saved_album_its_tracks(self):
        self.albums.saved = [replace(released(), name="Saved", item_id="7", provider="library")]
        await self.open_early(*SAVED)
        page = [("Saved", 193, True), ("夜明け", 0, False)]
        errors = (ResourceTemporarilyUnavailable("Busy"), MediaNotFoundError("Not found"))
        for minutes, error in enumerate(errors):
            with self.subTest(error=type(error).__name__), self.later(minutes * 61):
                self.apple.answer.side_effect = error
                self.assertEqual(await self.shown(*SAVED), page)
                self.assertFalse(self.albums.gone)
        self.apple.answer.side_effect = None
        self.apple.rows = [released()]
        with self.later(len(errors) * 61):
            page = [("Saved", 193, True), ("夜明け", 193, True)]
            self.assertEqual(await self.shown(*SAVED), page)

    async def test_simultaneous_readers_share_one_reload_and_keep_their_own_favorites(self):
        await self.open_early()
        self.apple.rows = [released()]
        # The reload is done while the first reader still waits for the names.
        self.slow_names(0.05)

        async def read(user):
            USER.set(user)
            (row,) = await self.page(*ALBUM)
            return row.duration, row.favorite

        rows = await asyncio.gather(read("fan"), read("guest"), read("fan"))
        self.assertEqual(rows, [(193, True), (193, False), (193, True)])
        self.assertEqual(self.apple.requests, 2)
        # A reader that got the early list before the reload reads again, without a request.
        reloads = self.view.reloads
        (row,) = await reloads.reload(
            [early(released())], partial(self.albums.tracks, *ALBUM), reloads.loaded - 1
        )
        self.assertEqual((row.duration, self.apple.requests), (193, 2))

    async def test_only_unreleased_apple_tracks_of_an_album_are_reloaded(self):
        other = replace(early(released()), provider="other", provider_mappings=set())
        unlinked = replace(early(released()), provider_mappings={mapping("2")})
        elsewhere = replace(mapping("7"), provider_domain="other", provider_instance="other--1")
        shared = early(released())
        shared.provider_mappings.add(elsewhere)
        for rows in ([released()], [shared], [other], [unlinked], []):
            self.apple.rows = rows
            await self.shown(str(id(rows)), ACCOUNT)
        self.assertEqual(self.apple.requests, 5)
        # A withdrawn track in a playlist looks the same but will not come back.
        reads = AsyncMock(return_value=[early(released())])

        async def playlist():
            return await reads()

        self.mass.command_handlers[OTHER_LIST] = self.handler(OTHER_LIST, playlist)
        (shown,) = await self.mass.command_handlers[OTHER_LIST].target()
        self.assertEqual(shown.name, "夜明け")
        reads.assert_awaited_once()
        self.assertEqual(self.apple.requests, 5)

    async def test_page_survives_a_failed_or_endless_second_read(self):
        await self.shown()  # From here on, no reload is due.
        rows = [early(released())]
        with patch.object(releases, "RELOAD_WAIT", 0.05):
            for warnings, answer in enumerate((asyncio.Event().wait, KeyError("gone"))):
                read = AsyncMock(side_effect=answer)
                async with asyncio.timeout(10):
                    self.assertIs(await self.view.reloads.reload(rows, read, -1), rows)
                read.assert_awaited_once()
                self.assertEqual(self.view.logger.warning.call_count, warnings)

    async def test_reload_keeps_the_details_of_tracks_that_were_already_out(self):
        """The play history finds its original titles through these details."""
        single = replace(released(), item_id="3")
        self.apple.rows = [single, early(released())]
        details = partial(self.mass.cache.get, "get_track.3", provider=ACCOUNT)
        await self.mass.cache.set("get_track.3", single.to_dict(), provider=ACCOUNT)
        await self.open_early()
        await self.shown()
        self.assertEqual(self.apple.requests, 2)
        self.assertEqual((await details())["duration"], 193)

    async def test_title_accepted_without_a_duration_is_checked_again_after_the_release(self):
        # The only recording MusicBrainz has for this ISRC turns out to be another one.
        # Without a Japanese artist name, each view also looks the credit up again.
        credit = [{"artist": {"id": "band", "name": "Example"}}]
        self.client.get_data.return_value = results(
            recording(**{"length": 300000, "artist-credit": credit})
        )
        self.assertEqual(await self.shown(), [("夜明け", 0, False)])
        self.apple.rows = [released()]
        start = monotonic()
        with patch.object(presentation, "monotonic") as clock:
            for minutes in range(0, 90, 11):
                clock.return_value = start + minutes * 60
                with self.later(3601 + minutes * 60):
                    rows = await self.shown()
        self.assertEqual(rows, [("Dawn", 193, True)])

    async def test_page_waits_for_names_only_once(self):
        await self.open_early()
        self.apple.rows = [released()]
        searches = 0

        async def answer(entity, **kwargs):
            nonlocal searches
            if entity != "recording":
                return None
            searches += 1
            if searches == 2:  # The one for the released track, with its duration.
                await asyncio.Event().wait()
            return results()

        self.client.get_data.side_effect = answer
        async with asyncio.timeout(10):
            with patch.object(catalog, "DISPLAY_WAIT", 60):
                self.assertEqual(await self.shown(), [("Dawn", 193, True)])
            while searches < 2:
                await asyncio.sleep(0.01)

    async def test_unload_cancels_a_reload_and_starts_no_other(self):
        await self.open_early()
        self.apple.answer.side_effect = asyncio.Event().wait
        self.enterContext(patch.object(releases, "RELOAD_WAIT", 60))
        page = asyncio.create_task(self.shown())
        async with asyncio.timeout(10):
            while not self.view.reloads.tasks:
                await asyncio.sleep(0.01)
            self.view.uninstall()
            self.assertEqual(await page, [("夜明け", 0, False)])
            # This page was requested before the unload.
            await self.shown()
        self.assertFalse(self.view.reloads.tasks)
        self.assertEqual(self.apple.requests, 2)
