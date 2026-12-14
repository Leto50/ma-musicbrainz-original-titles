"""Conservative decisions on MusicBrainz responses. No network or library writes."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

    from music_assistant.providers.musicbrainz.models import MusicBrainzRecording

KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\uff66-\uff9d]")
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3005]")
MAX_DURATION_DIFFERENCE_MS = 6000
# Apple can put these suffixes inside the name instead of its separate version field.
SUFFIX = re.compile(r"((?:\s+(?:Special|Deluxe|Limited) Edition)?(?:\s+-\s+(?:EP|Single))?)$", re.I)


def has_cjk(value: str) -> bool:
    return bool(KANA.search(value) or HAN.search(value))


def japanese_name(value: str, japanese_context: bool) -> str | None:
    """Require extra evidence for names written exclusively in shared Han characters."""
    value = value.strip()
    if KANA.search(value) or (japanese_context and HAN.search(value)):
        return value
    return None


def resource_relations(
    result: dict[str, Any], requested: dict[str, str], entity: str
) -> dict[str, dict[str, dict[str, Any]]]:
    """Collect all active links by requested Apple ID, including conflicting ones."""
    matches: dict[str, dict[str, dict[str, Any]]] = {}
    for entry in result.get("urls", []):
        if not (apple_id := requested.get(entry.get("resource"))):
            continue
        for rel in entry.get("relations", []):
            if rel.get("ended") or rel.get("type") not in {"streaming", "purchase for download"}:
                continue
            item = rel.get(entity) or {}
            if item.get("id") and item.get("name" if entity == "artist" else "title"):
                matches.setdefault(apple_id, {})[item["id"]] = item
    return matches


def album_title(
    original: str,
    releases: list[dict[str, Any]],
    *,
    jp_recording: bool,
    japanese_artist: bool = False,
    release_id: str | None = None,
    group_id: str | None = None,
) -> str | None:
    """Require consensus on title, release group and artist IDs across exact hits."""
    choices = set()
    for release in releases:
        group = release.get("release-group") or {}
        title = (release.get("title") or "").strip()
        artists = tuple(c.get("artist", {}).get("id") for c in release.get("artist-credit", []))
        if (
            release.get("status") != "Official"
            or not release.get("id")
            or not group.get("id")
            or not artists
            or not all(artists)
            or (release_id and release_id != release["id"])
            or (group_id and group_id != group["id"])
        ):
            return None
        language = (release.get("text-representation") or {}).get("language")
        if not japanese_name(
            title, japanese_artist or language == "jpn" or (jp_recording and language == "mul")
        ):
            return None
        choices.add((title, group["id"], artists))
    if len(choices) != 1:
        return None
    title, _, _ = choices.pop()
    suffix = SUFFIX.search(original)
    if suffix and suffix[1] and not title.casefold().endswith(suffix[1].casefold()):
        title += suffix[1]
    return title


def duration_matches(duration: int, length_ms: int | None) -> bool:
    return bool(
        duration and length_ms and abs(length_ms - duration * 1000) <= MAX_DURATION_DIFFERENCE_MS
    )


def matching_recordings(
    duration: int, recordings: Iterable[MusicBrainzRecording]
) -> dict[str, str]:
    return {r.id: r.title.strip() for r in recordings if duration_matches(duration, r.length)}


def recording_at_position(
    release: dict[str, Any], disc: int, position: int, isrc: str
) -> str | None:
    """Resolve a reused ISRC only if the release identifies the recording at this position."""
    for medium in release.get("media", []):
        if medium.get("position") != disc:
            continue
        for track in medium.get("tracks", []):
            if track.get("position") == position:
                recording = track.get("recording") or {}
                if isrc in (recording.get("isrcs") or []):
                    return recording.get("id")
    return None
