"""Regression tests for the mixed library/provider track list."""

import inspect
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from music_assistant.helpers.api import APICommandHandler
from music_assistant.providers.musicbrainz_original_titles.catalog import CatalogDisplay
from music_assistant_models.auth import Scope
from music_assistant_models.enums import ExternalID, MediaType
from music_assistant_models.media_items import (
    Artist,
    ItemMapping,
    ProviderMapping,
    Track,
    UniqueList,
)

COMMAND = "music/albums/album_tracks"
CODE = "JPABC2400001"
OTHER = "JPABC2400002"


def mapping(key="42", url=None):
    return ProviderMapping(
        item_id=key, provider_domain="apple_music", provider_instance="apple_music--1", url=url
    )


def artist(key="42", name="Example"):
    return ItemMapping(media_type=MediaType.ARTIST, item_id=key, provider="apple_music", name=name)


def track(key="2", code=CODE):
    return Track(
        provider="apple_music",
        item_id=key,
        name="Dawn",
        version="Live",
        provider_mappings={mapping(key)},
        duration=193,
        disc_number=1,
        track_number=int(key),
        artists=UniqueList([artist()]),
        external_ids={(ExternalID.ISRC, code)},
    )


def recording(code=CODE, **kwargs):
    return {
        "id": "recording",
        "isrcs": [code],
        "length": 193000,
        "title": "夜明け",
        "artist-credit": [{"artist": {"id": "band", "name": "テスト"}}],
        **kwargs,
    }


def results(*hits):
    return {"count": len(hits), "offset": 0, "recordings": list(hits)}


class TrackTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.items = [track()]

        async def original(item_id, provider_instance_id_or_domain):
            return self.items

        self.handler = APICommandHandler(
            command=COMMAND,
            target=original,
            signature=inspect.signature(original),
            type_hints={},
            required_scope=Scope.LIBRARY_READ,
        )
        self.lookup = AsyncMock(return_value=[])
        self.mass = SimpleNamespace(
            command_handlers={COMMAND: self.handler},
            music=SimpleNamespace(
                artists=SimpleNamespace(get_library_items_by_prov_id=self.lookup)
            ),
        )
        self.client = SimpleNamespace(
            get_data=AsyncMock(return_value=results(recording())), logger=Mock()
        )
        self.view = CatalogDisplay(self.mass, self.client, Mock())
        self.view.install()
        self.command = self.mass.command_handlers[COMMAND]
        self.addCleanup(self.view.uninstall)

    async def test_mixed_album_keeps_order_and_library_favorites(self):
        local = replace(track("1"), provider="library", name="朝", favorite=True)
        other = replace(track("3", OTHER), name="LATIN")
        self.items = [local, track(), other]
        before = [t.to_dict() for t in self.items]
        self.client.get_data.return_value = results(recording(OTHER, title="LATIN"), recording())
        shown = await self.command.target("15", "library")
        self.assertIs(shown[0], local)
        self.assertEqual([t.name for t in shown], ["朝", "夜明け", "LATIN"])
        self.assertEqual([t.artist_str for t in shown[1:]], ["テスト", "テスト"])
        for t, original in zip(shown, self.items, strict=True):
            self.assertEqual(t.uri, original.uri)
            self.assertEqual(t.provider_mappings, original.provider_mappings)
            self.assertEqual(t.version, original.version)
            self.assertEqual(t.favorite, original.favorite)
            self.assertEqual(t.sort_name, original.sort_name)
        self.assertEqual(before, [t.to_dict() for t in self.items])
        self.client.get_data.assert_awaited_once_with(
            "recording", query=f"isrc:{CODE} OR isrc:{OTHER}", limit="100"
        )
        self.lookup.assert_awaited_once_with(
            provider_domain="apple_music", provider_item_ids=["42"]
        )

    async def test_preserve_guests_even_on_timeout(self):
        self.items[0].artists.append(artist("43", "Guest"))
        self.lookup.return_value = [
            Artist(provider="library", item_id="1", name="テスト", provider_mappings={mapping()})
        ]
        self.client.get_data.side_effect = TimeoutError()
        (shown,) = await self.command.target("15", "library")
        self.assertEqual([a.name for a in shown.artists], ["テスト", "Guest"])
        self.assertEqual(shown.name, "Dawn")

    async def test_never_infer_guest_order_from_musicbrainz(self):
        self.items[0].artists.append(artist("43", "Guest"))
        (shown,) = await self.command.target("15", "library")
        self.assertEqual([a.name for a in shown.artists], ["Example", "Guest"])
        self.assertEqual(shown.name, "夜明け")

    async def test_skip_uncertain_recordings(self):
        for response in (
            results(recording(), recording(id="two")),
            results(recording(length=199001)),
            results(recording(OTHER)),
            results(recording(video=True)),
            dict(results(recording()), count=101),
            dict(results(recording()), offset=1),
        ):
            with self.subTest(response=response):
                self.client.get_data.return_value = response
                (shown,) = await self.command.target("15", "library")
                self.assertEqual(shown.name, "Dawn")
                self.assertEqual(shown.artist_str, "Example")
        self.items[0].external_ids.add((ExternalID.MB_RECORDING, "other"))
        self.client.get_data.return_value = results(recording())
        (shown,) = await self.command.target("15", "library")
        self.assertEqual(shown.name, "Dawn")

    async def test_linked_edition_only_for_missing_isrc(self):
        self.items[0].provider_mappings = {
            mapping("2", "https://music.apple.com/fr/album/example/91?i=2")
        }
        links = {
            "urls": [
                {
                    "resource": "https://music.apple.com/gb/album/91",
                    "relations": [{"type": "streaming", "release": {"id": "a", "title": "朝"}}],
                }
            ]
        }
        for position, codes, expected in ((2, [], "夜明け"), (1, [], "Dawn"), (2, [OTHER], "Dawn")):
            # Each scenario is an independent MusicBrainz catalog.
            self.view.names.catalog.clear()
            release = {
                "id": "a",
                "status": "Official",
                "media": [
                    {
                        "position": 1,
                        "tracks": [{"position": position, "recording": recording(isrcs=codes)}],
                    }
                ],
            }
            self.client.get_data.side_effect = [results(), links, release]
            (shown,) = await self.command.target("91", "apple_music")
            self.assertEqual(shown.name, expected)
        self.view.names.catalog.clear()
        self.client.get_data.reset_mock()
        self.client.get_data.side_effect = [results(recording(), recording(id="other"))]
        (shown,) = await self.command.target("91", "apple_music")
        self.assertEqual(shown.name, "Dawn")
        self.client.get_data.assert_awaited_once()

    async def test_library_other_services_and_invalid_codes_skip_musicbrainz(self):
        t = track()
        self.items = [
            replace(t, provider="library"),
            replace(t, provider="other", provider_mappings=set()),
        ]
        self.assertIs(await self.command.target("15", "library"), self.items)
        self.lookup.assert_not_awaited()
        self.items = [
            track(code="bad"),
            replace(t, external_ids={(ExternalID.ISRC, CODE), (ExternalID.ISRC, OTHER)}),
        ]
        await self.command.target("15", "apple_music")
        self.client.get_data.assert_not_awaited()

    async def test_scope_and_uninstall(self):
        self.assertEqual(self.command.required_scope, Scope.LIBRARY_READ)
        self.assertTrue(self.command.authenticated)
        self.view.uninstall()
        self.assertIs(self.mass.command_handlers[COMMAND], self.handler)
