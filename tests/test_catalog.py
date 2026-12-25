"""Exercise the API boundary without an Apple Music account or network."""

import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from music_assistant.helpers.api import APICommandHandler
from music_assistant.providers.musicbrainz_original_titles.catalog import (
    CatalogDisplay,
    catalog_title,
    official_editions,
)
from music_assistant_models.auth import Scope
from music_assistant_models.enums import ExternalID, MediaType
from music_assistant_models.media_items import Album, ItemMapping, ProviderMapping, UniqueList

LIST = "music/artists/artist_albums"


def album(name="First Light", provider="apple_music"):
    return Album(
        item_id="23",
        name=name,
        provider=provider,
        version="Single",
        provider_mappings={
            ProviderMapping(
                item_id="23", provider_domain=provider, provider_instance=provider + "--1"
            )
        },
        artists=UniqueList(
            [
                ItemMapping(
                    item_id="Example",
                    name="Example",
                    provider=provider,
                    media_type=MediaType.ARTIST,
                )
            ]
        ),
        external_ids={(ExternalID.BARCODE, "602475356509")},
    )


def edition(title="夜明け", group="one", artist="solo"):
    return {
        "barcode": "602475356509",
        "title": title,
        "id": "a",
        "status": "Official",
        "release-group": {"title": "夜明け", "id": group},
        "artist-credit": [{"artist": {"name": "テスト", "id": artist}}],
        "text-representation": {"language": "jpn"},
    }


class CatalogTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.items = [album()]

        async def original(
            controller, item_id, provider_instance_id_or_domain, provider_filter=None
        ):
            return self.items

        artists = SimpleNamespace(
            get_library_item_by_prov_id=AsyncMock(
                return_value=SimpleNamespace(
                    mbid="solo",
                    sort_name="Example",
                    name="テスト",
                    item_id="7",
                )
            ),
            get_library_artist_albums=AsyncMock(return_value=[]),
        )
        original = original.__get__(artists)
        self.original = APICommandHandler(
            command=LIST,
            target=original,
            signature=inspect.signature(original),
            type_hints={},
            required_scope=Scope.LIBRARY_READ,
        )
        self.mass = SimpleNamespace(
            command_handlers={LIST: self.original},
            music=SimpleNamespace(artists=artists, albums=SimpleNamespace()),
        )
        self.client = SimpleNamespace(
            get_data=AsyncMock(
                return_value={
                    "offset": 0,
                    "count": 1,
                    "releases": [edition()],
                }
            )
        )
        self.view = CatalogDisplay(self.mass, self.client, Mock())
        self.view.install()
        self.command = self.mass.command_handlers[LIST]
        self.addCleanup(self.view.uninstall)

    async def test_response_is_localized_without_mutating_provider_cache(self):
        before = self.items[0].to_dict()
        (shown,) = await self.command.target(
            item_id="17", provider_instance_id_or_domain="apple_music--1"
        )
        self.assertEqual(shown.name, "夜明け")
        self.assertEqual(shown.artist_str, "テスト")
        self.assertEqual(shown.uri, self.items[0].uri)
        self.assertEqual(shown.version, "Single")
        self.assertEqual(shown.provider_mappings, self.items[0].provider_mappings)
        self.assertEqual(self.items[0].to_dict(), before)

    async def test_library_and_other_services_pass_through(self):
        for provider in ("library", "other"):
            self.items = [album(provider=provider)]
            self.assertIs(await self.command.target("17", provider), self.items)
        self.client.get_data.assert_not_called()

    async def test_preserve_other_artists_on_collaborations(self):
        self.items[0].artists[0].name = "Other Band"
        self.items[0].artists[0].item_id = "555"
        (shown,) = await self.command.target("17", "apple_music")
        self.assertEqual(shown.artist_str, "Other Band")

    async def test_album_id_relation_can_identify_a_digital_edition(self):
        self.client.get_data.side_effect = [
            {"offset": 0, "count": 0, "releases": []},
            {
                "urls": [
                    {
                        "resource": "https://music.apple.com/gb/album/23",
                        "relations": [
                            {"type": "streaming", "release": {"id": "a", "title": "夜明け"}}
                        ],
                    }
                ]
            },
            edition(),
        ]
        (shown,) = await self.command.target("17", "apple_music")
        self.assertEqual(shown.name, "夜明け")
        self.assertTrue(
            all(
                not call.args[0].startswith("http") for call in self.client.get_data.await_args_list
            )
        )

    async def test_unavailable_musicbrainz_still_returns_library_name(self):
        self.mass.music.artists.get_library_artist_albums.return_value = [album("夜明け")]
        self.client.get_data.side_effect = TimeoutError()
        (shown,) = await self.command.target("17", "apple_music")
        self.assertEqual(shown.name, "夜明け")
        self.assertEqual(shown.artist_str, "テスト")

    async def test_permissions_and_unload(self):
        self.assertEqual(self.command.required_scope, Scope.LIBRARY_READ)
        self.assertTrue(self.command.authenticated)
        self.assertEqual(self.command.signature, self.original.signature)
        self.view.install()
        self.assertIs(self.mass.command_handlers[LIST], self.command)
        self.view.uninstall()
        self.assertIs(self.mass.command_handlers[LIST], self.original)

    def test_require_one_group_and_one_artist_credit(self):
        self.assertFalse(official_editions([edition(), edition(group="two")]))
        self.assertFalse(official_editions([edition(), edition(artist="guest")]))
        self.assertEqual(
            catalog_title(album(), [edition(), edition("夕焼け")], True), "First Light"
        )
        self.assertEqual(catalog_title(album(), [edition("Yoake")], True), "夜明け")
        self.assertEqual(catalog_title(album(), [edition("Yoake"), edition()], True), "夜明け")
