"""Format Apple tracks after Music Assistant has merged them with library tracks."""

from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from dataclasses import replace
from itertools import batched
from typing import TYPE_CHECKING, Any

from music_assistant.helpers.external_ids import is_valid_isrc
from music_assistant_models.enums import ExternalID
from music_assistant_models.media_items import Track, UniqueList

from .lookups import LOOKUP_ERRORS, AlbumLinks, apple_item, one_id
from .matching import duration_matches, has_cjk, japanese_name
from .remasters import position, remaster_title

if TYPE_CHECKING:
    from music_assistant.mass import MusicAssistant
    from music_assistant.providers.musicbrainz.api_client import MusicBrainzAPIClient
    from music_assistant_models.media_items import Artist, ItemMapping

type Recording = dict[str, Any]


TRACK_LINK = re.compile(
    r"https://music\.apple\.com/[a-z]{2}/album/(?:[^/?]+/)?([0-9]+)\?i=([0-9]+)"
)


def album_from_url(url: str | None, track_id: str) -> str | None:
    match = TRACK_LINK.fullmatch(url or "")
    return match[1] if match and match[2] == track_id else None


def linked_album(track: Track) -> str | None:
    """Only trust Apple album URLs that explicitly identify this track."""
    ids = {
        album_id
        for mapping in track.provider_mappings
        if (album_id := album_from_url(mapping.url, track.item_id))
    }
    return ids.pop() if len(ids) == 1 else None


async def missing_isrcs(
    client: MusicBrainzAPIClient,
    missing: dict[str, list[int]],
    items: dict[int, Track],
    resolved: dict[int, Recording],
    album_links: AlbumLinks,
) -> None:
    """An official digital edition may already be linked before its ISRCs are entered."""
    if not missing:
        return
    # Limit extra lookups for artist pages containing many separate singles.
    album_ids = tuple(missing)[:8]
    links = await album_links.get(album_ids)
    if links is None:
        return
    for key, candidates in links.items():
        if len(candidates) != 1:
            continue
        rid = next(iter(candidates))
        release = await client.get_data(f"release/{rid}?inc=recordings+artist-credits+isrcs")
        if not release or release.get("id") != rid or release.get("status") != "Official":
            continue
        for i in missing[key]:
            track = items[i]
            hit = position(release, track).get("recording") or {}
            if not hit.get("isrcs") and compatible(track, hit):
                resolved[i] = hit

    # Only for unlinked remasters. Never override an ambiguous link or a known ISRC.
    for album_id in album_ids:
        if album_id in links:
            continue
        for i in missing[album_id]:
            track = items[i]
            hit = await remaster_title(client, track)
            if hit and compatible(track, hit):
                resolved[i] = hit


def compatible(track: Track, hit: Recording) -> bool:
    return bool(
        hit.get("id")
        and not hit.get("video")
        and duration_matches(track.duration, hit.get("length"))
        and (not track.mbid or track.mbid == hit["id"])
    )


async def lookup_tracks(
    client: MusicBrainzAPIClient,
    items: dict[int, Track],
    codes: dict[int, str],
    album_links: AlbumLinks,
) -> dict[int, Recording]:
    """Search in batches, then check exact ISRCs independently of search rank."""
    resolved: dict[int, Recording] = {}
    missing: dict[str, list[int]] = defaultdict(list)
    try:
        async with asyncio.timeout(13):
            for batch in batched(sorted(set(codes.values())), 24, strict=False):
                query = " OR ".join(f"isrc:{code}" for code in batch)
                data = await client.get_data("recording", query=query, limit="100")
                if not data or data.get("offset") != 0:
                    continue
                hits = data.get("recordings") or []
                if data.get("count") != len(hits):
                    continue  # An unseen recording could make a match ambiguous.
                for i, code in codes.items():
                    if code not in batch:
                        continue
                    track = items[i]
                    exact = [r for r in hits if code in (r.get("isrcs") or [])]
                    matches = [r for r in exact if compatible(track, r)]
                    if len(matches) == 1:
                        resolved[i] = matches[0]
                    elif (
                        not exact
                        and code.startswith("JP")
                        and track.disc_number
                        and track.track_number
                        and (album_id := linked_album(track))
                    ):
                        missing[album_id].append(i)
            await missing_isrcs(client, missing, items, resolved, album_links)
    except LOOKUP_ERRORS as error:
        client.logger.debug("Partial MusicBrainz track lookup: %s", error)
    return resolved


def display_artist(
    artist: Artist | ItemMapping, local: Artist | None, credit: dict[str, Any], jp: bool
) -> Artist | ItemMapping:
    """Prefer the exact Apple artist mapping, even if the recording is unavailable."""
    if has_cjk(artist.name) or artist.provider.split("--")[0] != "apple_music":
        return artist
    if (
        local
        and has_cjk(local.name)
        and not (artist.mbid and local.mbid and artist.mbid != local.mbid)
    ):
        return replace(artist, name=local.name)
    source = credit.get("artist") or {}
    if not source.get("id") or any(
        a and a.mbid and a.mbid != source["id"] for a in (artist, local)
    ):
        return artist
    name = japanese_name(source.get("name") or "", jp) or japanese_name(
        credit.get("name") or "", jp
    )
    return replace(artist, name=name) if name else artist


async def display_tracks(
    mass: MusicAssistant, client: MusicBrainzAPIClient, rows: list[Track], album_links: AlbumLinks
) -> list[Track]:
    """Keep local rows intact and preserve order, guests, provider IDs and playback data."""
    items = {i: track for i, track in enumerate(rows) if apple_item(track, Track)}
    if not items:
        return rows
    artist_ids = {
        a.item_id
        for t in items.values()
        for a in t.artists
        if a.item_id.isdecimal()
        and a.provider.split("--")[0] == "apple_music"
        and not has_cjk(a.name)
    }
    locals_by_id = {}
    if artist_ids:
        artists = await mass.music.artists.get_library_items_by_prov_id(
            provider_domain="apple_music", provider_item_ids=sorted(artist_ids)
        )
        for artist in artists:
            for mapping in artist.provider_mappings:
                if mapping.provider_domain == "apple_music":
                    locals_by_id[mapping.item_id] = artist

    codes = {
        i: code
        for i, track in items.items()
        if track.duration and (code := one_id(track, ExternalID.ISRC)) and is_valid_isrc(code)
    }
    matches = await lookup_tracks(client, items, codes, album_links)
    output = list(rows)
    for i, track in items.items():
        code = codes.get(i, "")
        recording = matches.get(i, {})
        jp = code.startswith("JP")
        title = japanese_name(recording.get("title") or "", jp)
        name = track.name if has_cjk(track.name) else title or track.name
        credits = recording.get("artist-credit") or []
        # Never zip independent credit lists. A collaboration may be ordered differently.
        solo = credits[0] if len(credits) == len(track.artists) == 1 else {}
        artists = UniqueList(
            display_artist(a, locals_by_id.get(a.item_id), solo, jp) for a in track.artists
        )
        output[i] = replace(track, name=name, artists=artists)
    return output
