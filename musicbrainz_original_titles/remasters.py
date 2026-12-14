"""Identify the original spelling of a reissued track with a different ISRC."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .matching import duration_matches, has_cjk

if TYPE_CHECKING:
    from music_assistant.providers.musicbrainz.api_client import MusicBrainzAPIClient
    from music_assistant_models.media_items import Track


def position(release: dict[str, Any], track: Track) -> dict[str, Any]:
    rows = [
        row
        for medium in release.get("media", [])
        if medium.get("position") == track.disc_number
        for row in medium.get("tracks", [])
        if row.get("position") == track.track_number
    ]
    return rows[0] if len(rows) == 1 else {}


async def remaster_title(client: MusicBrainzAPIClient, track: Track) -> dict[str, Any] | None:
    """Require the official edition and an explicit romanization of the same recording."""
    if (
        not track.album
        or len(track.artists) != 1
        or has_cjk(track.name)
        or "remaster" not in track.version.casefold()
    ):
        return None
    album = track.album.name.removesuffix(f" [{track.version}]")
    artist = track.artists[0]
    if any(not v or len(v) > 160 or '"' in v or "\\" in v for v in (album, artist.name)):
        return None
    data = await client.get_data(
        "release", query=f'artist:"{artist.name}" AND release:"{album}"', limit="100"
    )
    if not data or data.get("offset") != 0 or data.get("count") != len(data.get("releases", [])):
        return None
    matches = [
        r
        for r in data["releases"]
        if r.get("title") == album
        and r.get("status") == "Official"
        and len(credits := r.get("artist-credit", [])) == 1
        and credits[0].get("name") == artist.name
    ]
    if len(matches) != 1 or not (group := (matches[0].get("release-group") or {}).get("id")):
        return None
    release = matches[0]
    if track.album.mbid and track.album.mbid != release["id"]:
        return None
    source = release["artist-credit"][0]["artist"]
    if artist.mbid and artist.mbid != source["id"]:
        return None
    editions = await client.get_data(
        "release", **{"release-group": group, "inc": "recordings+artist-credits", "limit": "100"}
    )
    if not editions or editions.get("release-count") != len(editions.get("releases", [])):
        return None
    aliases = set()
    recording = {}
    for edition in editions["releases"]:
        row = position(edition, track)
        hit = row.get("recording") or {}
        if edition["id"] == release["id"] and edition.get("status") == "Official":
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
        or credits[0]["artist"]["id"] != source["id"]
    ):
        return None
    return recording
