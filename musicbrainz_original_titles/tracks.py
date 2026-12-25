"""Format Apple tracks after Music Assistant has merged them with library tracks."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import replace
from itertools import batched
from typing import TYPE_CHECKING, Any

from music_assistant.helpers.external_ids import is_valid_isrc
from music_assistant_models.enums import ExternalID
from music_assistant_models.media_items import Track, UniqueList

from .lookups import LOOKUP_ERRORS, AlbumLinks, apple_item, lookup_recordings, one_id
from .matching import duration_matches, has_cjk, japanese_name
from .remasters import index_positions, remaster_titles

if TYPE_CHECKING:
    from collections.abc import Callable

    from music_assistant.mass import MusicAssistant
    from music_assistant_models.media_items import Artist, ItemMapping

    from .lookups import Client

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
    client: Client,
    missing: dict[str, list[int]],
    items: dict[int, Track],
    remember: Callable[[int, Recording], None],
    album_links: AlbumLinks,
    retry: set[str],
) -> None:
    """An official digital edition may already be linked before its ISRCs are entered."""
    editions: dict[str, list[int]] = defaultdict(list)
    unlinked = {}
    for batch in batched(missing, 10, strict=False):
        try:
            links = await album_links.get(batch)
        except LOOKUP_ERRORS:
            links = None
        if links is None:
            retry.update(items[i].item_id for key in batch for i in missing[key])
            continue
        for key in batch:
            candidates = links.get(key)
            if not candidates:
                unlinked.update((i, items[i]) for i in missing[key])
            elif len(candidates) == 1:
                editions[next(iter(candidates))].extend(missing[key])

    for rid, indices in editions.items():
        try:
            release = await client.get_data(f"release/{rid}?inc=recordings+artist-credits+isrcs")
        except LOOKUP_ERRORS:
            release = None
        if not release or release.get("id") != rid or not release.get("media"):
            retry.update(items[i].item_id for i in indices)
            continue
        if release.get("status") != "Official":
            continue
        positions = index_positions(release)
        for i in indices:
            track = items[i]
            row = positions.get((track.disc_number, track.track_number), {})
            hit = row.get("recording") or {}
            if not hit.get("isrcs") and compatible(track, hit):
                remember(i, hit)

    # Only for unlinked remasters. Never override an ambiguous link or a known ISRC.
    for i, hit in (await remaster_titles(client, unlinked, retry)).items():
        if compatible(items[i], hit):
            remember(i, hit)


def compatible(track: Track, hit: Recording) -> bool:
    """Apple Music has no duration before a release. Its ISRC must then be unique."""
    return bool(
        hit.get("id")
        and not hit.get("video")
        and (not track.duration or duration_matches(track.duration, hit.get("length")))
        and (not track.mbid or track.mbid == hit["id"])
    )


async def lookup_tracks(
    client: Client,
    items: dict[int, Track],
    codes: dict[int, str],
    album_links: AlbumLinks,
    retry: set[str] | None = None,
    *,
    on_match: Callable[[int, Recording], None] | None = None,
) -> dict[int, Recording]:
    """Fetch each code once but validate each track's duration and MBID independently."""
    if retry is None:
        retry = set()
    resolved: dict[int, Recording] = {}

    def remember(i: int, hit: Recording) -> None:
        resolved[i] = hit
        if on_match:
            on_match(i, hit)

    missing: dict[str, list[int]] = defaultdict(list)
    by_code: dict[str, list[int]] = defaultdict(list)
    for i, code in codes.items():
        by_code[code].append(i)
    for batch in batched(sorted(by_code), 24, strict=False):
        try:
            hits = await lookup_recordings(client, batch)
        except LOOKUP_ERRORS:
            hits = {}
        for code in batch:
            exact = hits.get(code)
            if exact is None:
                retry.update(items[i].item_id for i in by_code[code])
                continue
            for i in by_code[code]:
                track = items[i]
                matches = [r for r in exact if compatible(track, r)]
                if len(matches) == 1:
                    remember(i, matches[0])
                elif (
                    not exact
                    and track.duration
                    and code.startswith("JP")
                    and track.disc_number
                    and track.track_number
                    and (album_id := linked_album(track))
                ):
                    missing[album_id].append(i)
    if missing:
        await missing_isrcs(client, missing, items, remember, album_links, retry)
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
    mass: MusicAssistant,
    client: Client,
    rows: list[Track],
    album_links: AlbumLinks,
    *,
    retry: set[str] | None = None,
    publish: Callable[[Track, Track], None] | None = None,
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

    if retry is None:
        retry = set()
    codes = {}
    for i, track in items.items():
        if has_cjk(track.name):
            # A recording can only improve a solo credit without guessing guest order.
            if len(track.artists) != 1:
                continue
            artist = track.artists[0]
            local = display_artist(artist, locals_by_id.get(artist.item_id), {}, False)
            if has_cjk(local.name) or artist.provider.partition("--")[0] != "apple_music":
                continue
        code = one_id(track, ExternalID.ISRC)
        if code and is_valid_isrc(code):
            codes[i] = code
        if i not in codes or not track.duration:
            # The missing field can still arrive. Never record a confirmed miss.
            retry.add(track.item_id)
    output = list(rows)

    def format_row(i: int, recording: Recording) -> None:
        track = items[i]
        jp = codes.get(i, "").startswith("JP")
        title = japanese_name(recording.get("title") or "", jp)
        name = track.name if has_cjk(track.name) else title or track.name
        credits = recording.get("artist-credit") or []
        # Never zip independent credit lists. A collaboration may be ordered differently.
        solo = credits[0] if len(credits) == len(track.artists) == 1 else {}
        artists = None
        for index, artist in enumerate(track.artists):
            shown = display_artist(artist, locals_by_id.get(artist.item_id), solo, jp)
            if shown is not artist:
                if artists is None:
                    artists = list(track.artists)
                artists[index] = shown
        if artists is not None:
            output[i] = replace(track, name=name, artists=UniqueList(artists))
        elif name != track.name:
            output[i] = replace(track, name=name)
        # Expose successful batches before slower edition lookups. The caller
        # decides whether unresolved fields can be cached after all checks finish.
        if publish and recording and output[i] is not track:
            publish(track, output[i])

    matches = await lookup_tracks(client, items, codes, album_links, retry, on_match=format_row)
    for i in items:
        if i not in matches:
            format_row(i, {})
    return output
