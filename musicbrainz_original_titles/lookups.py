"""Shared MusicBrainz requests for library and catalog names."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from typing import Any
from urllib.parse import urlencode

from aiohttp import ClientError, ClientResponseError
from music_assistant.helpers import throttle_retry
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


def request_priority(name: str) -> AbstractContextManager[None]:
    """Set MA's throttler priority. Music Assistant 2.10 has no priorities."""
    if not hasattr(throttle_retry, "request_priority"):
        return nullcontext()
    return throttle_retry.request_priority(throttle_retry.RequestPriority[name])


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

# Requests allowed per batch to isolate identifiers with more than 100 results.
SEARCH_BUDGET = 12


def uncached(client: MusicBrainzAPIClient) -> Callable[..., Awaitable[Any]]:
    """Let EvidenceClient alone decide how long an answer is good for.

    MA keeps get_data answers for 30 days, even an empty one. Data added to
    MusicBrainz after a first look would stay hidden. MA 2.10 has no other read.
    """
    return getattr(client, "fetch_data", None) or client.get_data


async def _search(
    client: MusicBrainzAPIClient,
    entity: str,
    field: str,
    terms: tuple[str, ...],
    budget: list[int] | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Return complete rows and the terms left unresolved by an overflow.

    Only split a confirmed overflow. Never accept a partially ranked result.
    """
    if budget is None:
        budget = [SEARCH_BUDGET]
    if budget[0] <= 0:
        return [], set(terms)
    budget[0] -= 1
    query = " OR ".join(f"{field}:{term}" for term in terms)
    try:
        result = await uncached(client)(entity, query=query, limit="100")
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
            return rows, set()

    # Bisect until the overflowing identifier is isolated, within a fixed
    # request budget even for pathological popular identifiers.
    middle = len(terms) // 2
    if not middle or budget[0] < 2:
        # Leave these terms unresolved. Never let them fail their batch-mates.
        return [], set(terms)
    left, missed_left = await _search(client, entity, field, terms[:middle], budget)
    right, missed_right = await _search(client, entity, field, terms[middle:], budget)
    # A recording can have ISRCs in both halves. Preserve all distinct candidates.
    rows = list({row["id"]: row for row in left + right}.values())
    return rows, missed_left | missed_right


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
        rows, missed = await _search(raw, "recording", "isrc", ids)
        for recording in rows:
            matching = grouped.keys() & (recording.get("isrcs") or [])
            if not matching or not recording.get("id"):
                raise ValueError("Unrelated MusicBrainz recording")
            candidate = _candidate(recording)
            for code in matching:
                grouped[code].append(candidate)
        return {code: rows for code, rows in grouped.items() if code not in missed}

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
        rows, missed = await _search(raw, "artist", "arid", ids)
        for artist in rows:
            key = artist.get("id")
            if key not in matches or matches[key] or not artist.get("name"):
                raise ValueError("Unrelated or ambiguous MusicBrainz artist")
            matches[key] = _pick(artist, "id", "name", "country")
        return {key: row for key, row in matches.items() if key not in missed}

    # An empty dict is a confirmed miss. An absent key is unknown.
    if isinstance(client, EvidenceClient):
        return await client.lookup("arid", mbids, 24, fetch)
    return await fetch(mbids)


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
        rows, missed = await _search(raw, "release", "barcode", terms)
        for release in rows:
            value = release.get("barcode")
            if not value or value not in variants or not release.get("id"):
                raise ValueError("Unrelated MusicBrainz release")
            key = normalize_external_id(ExternalID.BARCODE, value)
            matches[key].append(_candidate(release))
        return {
            code: rows
            for code, rows in matches.items()
            if not missed & {code, *external_id_lookup_values(ExternalID.BARCODE, code)}
        }

    # An empty list is a confirmed miss. An absent key is unknown. Compact
    # searches send only GTIN-14 terms, so never share their misses.
    ids = tuple(dict.fromkeys(normalize_external_id(ExternalID.BARCODE, v) for v in barcodes))
    if isinstance(client, EvidenceClient):
        kind = "barcode" if compact else "barcode_variants"
        return await client.lookup(kind, ids, 32 if compact else 5, fetch)
    try:
        return await fetch(ids)
    except ValueError:
        return {}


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
        result = await uncached(raw)(endpoint, inc=entity + "-rels")
        if result is None:
            # MA returns None for a 404: MusicBrainz knows none of these URLs.
            return {key: {} for key in ids}
        if not isinstance(result.get("urls"), list):
            raise ValueError("Invalid MusicBrainz URL response")
        matches = resource_relations(result, requested, entity)
        return {
            key: {
                mbid: _pick(entry, "id", "name", "country", "title", "barcode")
                for mbid, entry in matches.get(key, {}).items()
            }
            for key in ids
        }

    # An empty dict is a confirmed miss. An absent key is unknown.
    if isinstance(client, EvidenceClient):
        return await client.lookup("apple_" + kind, keys, 10, fetch)
    try:
        return await fetch(keys)
    except ValueError:
        return None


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
                if i in links:
                    self.pending.pop(i, None)
                    self.results[i] = links[i]
            if any(i not in self.results for i in ids):
                return None  # Unknown links must not read as unlinked editions.
        return {i: self.results[i] for i in ids if self.results.get(i)}
