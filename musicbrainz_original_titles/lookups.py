"""Shared MusicBrainz requests for library and catalog names."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Any
from urllib.parse import urlencode

from aiohttp import ClientError
from music_assistant.helpers.external_ids import external_id_lookup_values, normalize_external_id
from music_assistant.providers.musicbrainz.api_client import MusicBrainzAPIClient
from music_assistant_models.enums import ExternalID
from music_assistant_models.errors import MusicAssistantError
from music_assistant_models.media_items import Album, Artist, Track

from .matching import resource_relations

type Item = Artist | Album | Track
type Release = dict[str, Any]
LOOKUP_ERRORS = (ClientError, MusicAssistantError, TimeoutError, ValueError)


def apple_item(item: Any, kind: type[Album] | type[Track] | type[Artist]) -> bool:
    return (
        isinstance(item, kind)
        and item.provider != "library"
        and item.item_id.isdecimal()
        and {m.provider_domain for m in item.provider_mappings} == {"apple_music"}
    )


def one_id(item: Item, kind: ExternalID) -> str | None:
    values = {normalize_external_id(k, v) for k, v in item.external_ids if k == kind}
    return values.pop() if len(values) == 1 else None


async def lookup_releases(
    client: MusicBrainzAPIClient, barcodes: tuple[str, ...], *, compact: bool = False
) -> dict[str, list[Release]]:
    """Read the actual edition fields omitted by MA's slim barcode model."""
    variants = {
        variant
        for code in barcodes
        for variant in external_id_lookup_values(ExternalID.BARCODE, code)
        if variant.isdigit()
    }
    # The MusicBrainz barcode index accepts GTIN-14. For a live discography,
    # send one term per product, but still validate each hit against all UPC/EAN forms.
    terms = barcodes if compact else sorted(variants)
    query = " OR ".join(f"barcode:{value}" for value in terms)
    result = await client.get_data("release", query=query, limit="100")
    if not result or result.get("offset") != 0:
        return {}
    releases = result.get("releases") or []
    if result.get("count") != len(releases):
        return {}
    matches: dict[str, list[Release]] = defaultdict(list)
    for release in releases:
        value = release.get("barcode")
        if not value or value not in variants:
            return {}
        matches[normalize_external_id(ExternalID.BARCODE, value)].append(release)
    return matches


async def apple_relations(
    client: MusicBrainzAPIClient, keys: tuple[str, ...], kind: str
) -> dict[str, dict[str, dict[str, Any]]] | None:
    """Match storefront URLs inside MusicBrainz, without sending a request to Apple."""
    requested = {
        f"https://music.apple.com/{region}/{kind}/{key}": key
        for key in keys
        for region in ("fr", "gb", "us", "jp")
    }
    entity = "artist" if kind == "artist" else "release"
    endpoint = "url?" + urlencode({"resource": list(requested)}, doseq=True)
    result = await client.get_data(endpoint, inc=entity + "-rels")
    if not result or "urls" not in result:
        return None
    return resource_relations(result, requested, entity)


class AlbumLinks:
    """Share a batch of MusicBrainz URL relations between track and album lookups."""

    def __init__(self, client: MusicBrainzAPIClient, related: Iterable[str] = ()) -> None:
        self.client = client
        self.pending = dict.fromkeys(related)
        self.results: dict[str, dict[str, Release]] = {}

    async def get(self, ids: tuple[str, ...]) -> dict[str, dict[str, Release]] | None:
        wanted = [i for i in ids if i not in self.results]
        if wanted:
            # Put the missing ISRCs first, then use free slots for their album labels.
            batch = tuple(dict.fromkeys([*wanted, *self.pending]))[:10]
            links = await apple_relations(self.client, batch, "album")
            if links is None:
                return None
            for i in batch:
                self.pending.pop(i, None)
                self.results[i] = links.get(i, {})
        return {i: self.results[i] for i in ids if self.results.get(i)}
