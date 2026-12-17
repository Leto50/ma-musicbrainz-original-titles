"""Identify the original spelling of a reissued track with a different ISRC."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

from .lookups import LOOKUP_ERRORS
from .matching import duration_matches, has_cjk

if TYPE_CHECKING:
    from music_assistant_models.media_items import Track

    from .lookups import Client

type Row = dict[str, Any]
type Position = tuple[int, int]


def index_positions(release: Row) -> dict[Position, Row]:
    """Accept only a unique track at a given disc and position."""
    rows: dict[Position, Row] = {}
    for medium in release.get("media") or ():
        for row in medium.get("tracks") or ():
            if (disc := medium.get("position")) and (number := row.get("position")):
                key = (disc, number)
                rows[key] = {} if key in rows else row
    return rows


async def _official_release(client: Client, artist: str, album: str) -> Row | None:
    data = await client.get_data(
        "release", query=f'artist:"{artist}" AND release:"{album}"', limit="100"
    )
    if not data or data.get("offset") != 0 or data.get("count") != len(data.get("releases", [])):
        raise ValueError("Incomplete remaster search")
    matches = [
        r
        for r in data.get("releases", [])
        if r.get("title") == album
        and r.get("status") == "Official"
        and len(credits := r.get("artist-credit", [])) == 1
        and credits[0].get("name") == artist
    ]
    return matches[0] if len(matches) == 1 else None


async def _group_tracks(client: Client, group: str) -> dict[Position, list[tuple[Row, Row]]]:
    editions = await client.get_data(
        "release", **{"release-group": group, "inc": "recordings+artist-credits", "limit": "100"}
    )
    if not editions or editions.get("release-count") != len(editions.get("releases", [])):
        raise ValueError("Incomplete remaster group")
    tracks = defaultdict(list)
    for edition in editions.get("releases", []):
        for key, row in index_positions(edition).items():
            if row:
                tracks[key].append((edition, row))
    return tracks


def _match(
    track: Track, release_id: str, artist_id: str, rows: list[tuple[Row, Row]]
) -> Row | None:
    """Require the official edition and an explicit romanization of the same recording."""
    aliases = set()
    recording = {}
    for edition, row in rows:
        hit = row.get("recording") or {}
        if edition.get("id") == release_id and edition.get("status") == "Official":
            recording = hit
        if (
            edition.get("status") == "Pseudo-Release"
            and row.get("title", "").casefold() == track.name.casefold()
            and duration_matches(track.duration, row.get("length"))
        ):
            aliases.add(hit.get("id"))
    credits = recording.get("artist-credit") or []
    if (
        not recording.get("id")
        or aliases != {recording["id"]}
        or len(credits) != 1
        or (credits[0].get("artist") or {}).get("id") != artist_id
    ):
        return None
    return recording


async def remaster_titles(
    client: Client, tracks: dict[int, Track], retry: set[str]
) -> dict[int, Row]:
    """Search once per artist/album and index each release group only once per job."""
    searches: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, track in tracks.items():
        if (
            not track.album
            or len(track.artists) != 1
            or has_cjk(track.name)
            or "remaster" not in track.version.casefold()
        ):
            continue
        album = track.album.name.removesuffix(f" [{track.version}]")
        artist = track.artists[0].name
        if any(not v or len(v) > 160 or '"' in v or "\\" in v for v in (album, artist)):
            continue
        searches[artist, album].append(i)

    groups: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for (artist, album), indices in searches.items():
        try:
            release = await _official_release(client, artist, album)
        except LOOKUP_ERRORS:
            retry.update(tracks[i].item_id for i in indices)
            continue
        if not release or not (group := (release.get("release-group") or {}).get("id")):
            continue
        rid = release.get("id")
        aid = (release["artist-credit"][0].get("artist") or {}).get("id")
        if not rid or not aid:
            continue
        for i in indices:
            track = tracks[i]
            if track.album and track.album.mbid and track.album.mbid != rid:
                continue
            if track.artists[0].mbid and track.artists[0].mbid != aid:
                continue
            groups[group].append((i, rid, aid))

    matches = {}
    for group, candidates in groups.items():
        try:
            positions = await _group_tracks(client, group)
        except LOOKUP_ERRORS:
            retry.update(tracks[i].item_id for i, _, _ in candidates)
            continue
        for i, rid, aid in candidates:
            track = tracks[i]
            rows = positions.get((track.disc_number, track.track_number), [])
            if hit := _match(track, rid, aid, rows):
                matches[i] = hit
    return matches


async def remaster_title(client: Client, track: Track) -> Row | None:
    """Check a single track using the same evidence as a grouped lookup."""
    return (await remaster_titles(client, {0: track}, set())).get(0)
