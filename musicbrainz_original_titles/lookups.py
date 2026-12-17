"""Shared MusicBrainz requests for library and catalog names."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any
from urllib.parse import urlencode

from aiohttp import ClientError, ClientResponseError
from music_assistant.helpers.external_ids import external_id_lookup_values, normalize_external_id
from music_assistant.providers.musicbrainz.api_client import MusicBrainzAPIClient
from music_assistant_models.enums import ExternalID
from music_assistant_models.errors import MusicAssistantError
from music_assistant_models.media_items import Album, Artist, Track

from .evidence import EvidenceClient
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


type Client = MusicBrainzAPIClient | EvidenceClient


async def _search(
    client: MusicBrainzAPIClient,
    entity: str,
    field: str,
    terms: tuple[str, ...],
    depth: int = 0,
) -> list[dict[str, Any]]:
    """Only split a confirmed overflow. Never accept a partially ranked result."""
    query = " OR ".join(f"{field}:{term}" for term in terms)
    try:
        result = await client.get_data(entity, query=query, limit="100")
    except ClientResponseError as error:
        if error.status not in (413, 414):
            raise
    else:
        if not result or result.get("offset") != 0:
            raise ValueError("Invalid MusicBrainz search response")
        rows = result.get(entity + "s")
        count = result.get("count")
        if not isinstance(rows, list) or not isinstance(count, int) or count < len(rows):
            raise ValueError("Invalid MusicBrainz search result count")
        if count == len(rows):
            return rows

    # At most seven requests, even for pathological popular identifiers.
    middle = len(terms) // 2
    if not middle or depth >= 2:
        raise ValueError("MusicBrainz result set exceeds the lookup budget")
    left = await _search(client, entity, field, terms[:middle], depth + 1)
    right = await _search(client, entity, field, terms[middle:], depth + 1)
    # A recording can have ISRCs in both halves. Preserve all distinct candidates.
    return list({row["id"]: row for row in left + right}.values())


def _pick(data: dict, *fields: str) -> dict:
    return {key: data[key] for key in fields if key in data}


def _candidate(data: dict) -> dict:
    """Drop bulky release lists, tags, aliases and other unused search fields."""
    item = _pick(data, "id", "title", "isrcs", "length", "video", "barcode", "status")
    if "release-group" in data:
        item["release-group"] = _pick(data["release-group"] or {}, "id", "title")
    if "text-representation" in data:
        item["text-representation"] = _pick(data["text-representation"] or {}, "language")
    if "artist-credit" in data:
        item["artist-credit"] = [
            {
                **_pick(credit, "name"),
                "artist": _pick(credit.get("artist") or {}, "id", "name", "sort-name", "country"),
            }
            for credit in data["artist-credit"]
        ]
    return item


async def lookup_recordings(
    client: Client, codes: tuple[str, ...]
) -> dict[str, list[dict[str, Any]]]:
    """Group all candidates by exact ISRC. A valid empty list is a confirmed miss."""
    raw = client.client if isinstance(client, EvidenceClient) else client

    async def fetch(ids: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = {code: [] for code in ids}
        for recording in await _search(raw, "recording", "isrc", ids):
            matching = grouped.keys() & (recording.get("isrcs") or [])
            if not matching or not recording.get("id"):
                raise ValueError("Unrelated MusicBrainz recording")
            candidate = _candidate(recording)
            for code in matching:
                grouped[code].append(candidate)
        return grouped

    if isinstance(client, EvidenceClient):
        return await client.lookup("isrc", codes, 24, fetch)
    return await fetch(codes)


async def lookup_artists(client: Client, mbids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Require the exact MBID, irrespective of the artist search ranking."""
    raw = client.client if isinstance(client, EvidenceClient) else client

    async def fetch(ids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
        if not all(re.fullmatch(r"[a-zA-Z0-9-]+", key) for key in ids):
            raise ValueError("Invalid artist identifier")
        matches = {key: {} for key in ids}
        for artist in await _search(raw, "artist", "arid", ids):
            key = artist.get("id")
            if key not in matches or matches[key] or not artist.get("name"):
                raise ValueError("Unrelated or ambiguous MusicBrainz artist")
            matches[key] = _pick(artist, "id", "name", "country")
        return matches

    if isinstance(client, EvidenceClient):
        rows = await client.lookup("arid", mbids, 24, fetch)
    else:
        rows = await fetch(mbids)
    return {key: row for key, row in rows.items() if row}


async def lookup_releases(
    client: Client, barcodes: tuple[str, ...], *, compact: bool = False
) -> dict[str, list[Release]]:
    """Validate all UPC/EAN forms against the requested canonical GTIN-14 codes."""
    raw = client.client if isinstance(client, EvidenceClient) else client

    async def fetch(ids: tuple[str, ...]) -> dict[str, list[Release]]:
        variants = {
            variant
            for code in ids
            for variant in external_id_lookup_values(ExternalID.BARCODE, code)
            if variant.isdigit()
        }
        terms = ids if compact else tuple(sorted(variants))
        matches: dict[str, list[Release]] = {code: [] for code in ids}
        for release in await _search(raw, "release", "barcode", terms):
            value = release.get("barcode")
            if not value or value not in variants or not release.get("id"):
                raise ValueError("Unrelated MusicBrainz release")
            key = normalize_external_id(ExternalID.BARCODE, value)
            matches[key].append(_candidate(release))
        return matches

    ids = tuple(dict.fromkeys(normalize_external_id(ExternalID.BARCODE, v) for v in barcodes))
    if isinstance(client, EvidenceClient):
        rows = await client.lookup("barcode", ids, 32 if compact else 5, fetch)
    else:
        try:
            rows = await fetch(ids)
        except ValueError:
            return {}
    return {key: row for key, row in rows.items() if row}


async def apple_relations(
    client: Client, keys: tuple[str, ...], kind: str
) -> dict[str, dict[str, dict[str, Any]]] | None:
    """Match storefront URLs inside MusicBrainz, without sending a request to Apple."""
    raw = client.client if isinstance(client, EvidenceClient) else client

    async def fetch(ids: tuple[str, ...]) -> dict[str, dict[str, dict[str, Any]]]:
        requested = {
            f"https://music.apple.com/{region}/{kind}/{key}": key
            for key in ids
            for region in ("fr", "gb", "us", "jp")
        }
        entity = "artist" if kind == "artist" else "release"
        endpoint = "url?" + urlencode({"resource": list(requested)}, doseq=True)
        result = await raw.get_data(endpoint, inc=entity + "-rels")
        if not result or not isinstance(result.get("urls"), list):
            raise ValueError("Invalid MusicBrainz URL response")
        matches = resource_relations(result, requested, entity)
        return {
            key: {
                mbid: _pick(entry, "id", "name", "country", "title", "barcode")
                for mbid, entry in matches.get(key, {}).items()
            }
            for key in ids
        }

    if isinstance(client, EvidenceClient):
        rows = await client.lookup("apple_" + kind, keys, 10, fetch)
    else:
        try:
            rows = await fetch(keys)
        except ValueError:
            return None
    return {key: row for key, row in rows.items() if row}


class AlbumLinks:
    """Share a batch of MusicBrainz URL relations between track and album lookups."""

    def __init__(self, client: Client, related: Iterable[str] = ()) -> None:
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
