"""An album page of Music Assistant's real controllers and Apple provider.

Only the answers of Apple Music and MusicBrainz are simulated. These tests notice
when a server update changes how album pages are assembled or cached.
"""

import asyncio
import tempfile
import threading
import unittest
from functools import partial
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from music_assistant.controllers.config import ConfigController
from music_assistant.controllers.discovery import DiscoveryController
from music_assistant.mass import MusicAssistant
from music_assistant.providers import apple_music
from music_assistant.providers.apple_music.provider import AppleMusicProvider
from music_assistant.providers.musicbrainz_original_titles import releases
from music_assistant.providers.musicbrainz_original_titles.catalog import CatalogDisplay
from music_assistant_models.errors import MediaNotFoundError
from music_assistant_models.provider import ProviderManifest
from test_tracks import CODE, COMMAND, recording, results

ACCOUNT = "apple_music--1"
URL = "https://music.apple.com/fr/album/first/91"
EARLY = [("夜明け", 0, False)]
RELEASED = [("夜明け", 193, True)]


class AppleMusic:
    """Answer like Apple's catalog before and after the release of an album."""

    def __init__(self):
        self.released = False
        self.found = True
        self.requests = 0

    async def get_data(self, endpoint, **kwargs):
        if endpoint == "catalog/fr/albums/91":
            # Apple marks the album itself as playable before its release.
            album = {"name": "First", "artistName": "Example", "url": URL}
            album["playParams"] = {"id": "91"}
            return {"data": [{"id": "91", "type": "albums", "attributes": album}]}
        if endpoint == "catalog/fr/albums/91/tracks" and self.found:
            self.requests += 1
        elif endpoint != "catalog/fr/songs/2":
            raise MediaNotFoundError(endpoint)
        song = {"name": "Dawn", "artistName": "Example", "isrc": CODE, "url": f"{URL}?i=2"}
        if self.released:
            song |= {"durationInMillis": 193000, "playParams": {"id": "2"}}
        return {"data": [{"id": "2", "type": "songs", "attributes": song}]}


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(patch.dict("os.environ"))
        self.mass = mass = MusicAssistant(folder.name, folder.name)
        mass.loop, mass.loop_thread_id = asyncio.get_running_loop(), threading.get_ident()
        mass.config = ConfigController(mass)
        await mass.config.setup()
        mass.discovery = DiscoveryController(mass)
        await mass._load_core_controllers()
        for controller in (mass.translations, mass.cache, mass.music):
            controller.config = await mass.config.get_core_config(controller.domain)
            await controller.setup(controller.config)
            self.addAsyncCleanup(controller.close)
        mass._register_api_commands()

        manifest = Path(apple_music.__file__).with_name("manifest.json")
        config = Mock(instance_id=ACCOUNT, get_value=lambda key, default=None: default or "GLOBAL")
        self.provider = AppleMusicProvider(
            mass, await ProviderManifest.parse(str(manifest)), config
        )
        self.apple = AppleMusic()
        self.provider.api_client.get_data = self.apple.get_data
        self.provider._storefront, self.provider.available = "fr", True
        mass._providers[ACCOUNT] = self.provider

        async def musicbrainz(entity, **kwargs):
            return results(recording()) if entity == "recording" else None

        client = SimpleNamespace(get_data=AsyncMock(side_effect=musicbrainz), logger=Mock())
        self.view = CatalogDisplay(mass, client, Mock())
        self.view.install()
        self.addCleanup(self.view.uninstall)

    async def read(self, target, album, provider):
        rows = await target(item_id=album, provider_instance_id_or_domain=provider)
        return [(row.name, row.duration, row.available) for row in rows]

    async def check(self, *album):
        page = partial(self.read, self.mass.command_handlers[COMMAND].target, *album)
        own = partial(self.read, self.mass.music.albums.tracks, *album)
        self.assertEqual(await page(), EARLY)
        self.assertEqual(self.apple.requests, 2)
        self.assertFalse((await self.provider.get_track("2")).available)
        self.apple.released = True
        self.assertEqual(await own(), [("Dawn", 0, False)])
        with patch.object(releases, "monotonic", return_value=monotonic() + 3601):
            self.apple.found = False
            self.assertEqual(await page(), EARLY)
        self.assertFalse((await self.provider.get_track("2")).available)
        with patch.object(releases, "monotonic", return_value=monotonic() + 3601 + 61):
            self.apple.found = True
            self.assertEqual(await page(), RELEASED)
        self.assertEqual(await own(), [("Dawn", 193, True)])
        self.assertTrue((await self.provider.get_track("2")).available)
        self.assertEqual(self.apple.requests, 3)
        self.view.logger.warning.assert_not_called()

    async def test_catalog_album_is_repaired_after_its_release(self):
        await self.check("91", ACCOUNT)

    async def test_imported_tracks_are_repaired_by_the_next_library_sync(self):
        """MA can import the tracks of saved albums, from the same 30-day list."""
        saved = await self.mass.music.albums.add_item_to_library(
            await self.provider.get_album("91")
        )
        sync = partial(self.provider.import_album_tracks, "91", saved)
        await sync()
        self.apple.released = True
        await sync()
        page = partial(
            self.read, self.mass.command_handlers[COMMAND].target, saved.item_id, "library"
        )
        self.assertEqual(await page(), [("Dawn", 0, False)])
        await sync()
        if releases.invalidate_listings:  # MA does so by itself after 15 minutes.
            await releases.invalidate_listings(self.mass, saved)
        self.assertEqual(await page(), [("Dawn", 193, True)])

    async def test_saved_album_is_repaired_and_never_marked_as_gone(self):
        albums = self.mass.music.albums
        saved = await albums.add_item_to_library(await self.provider.get_album("91"))
        await self.check(saved.item_id, "library")
        saved = await albums.get_library_item(saved.item_id)
        self.assertEqual([link.available for link in saved.provider_mappings], [True])
