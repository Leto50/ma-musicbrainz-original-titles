"""Collect changed library IDs even when Music Assistant suppresses per-item events."""

from __future__ import annotations

from itertools import batched
from typing import TYPE_CHECKING

from music_assistant_models.enums import MediaType

if TYPE_CHECKING:
    from music_assistant.helpers.database import DatabaseConnection

    from .presentation import Key

type Changes = dict[MediaType, set[int]]
KINDS = (MediaType.ARTIST, MediaType.ALBUM, MediaType.TRACK)

# Table, columns affecting matching or display, and the identities to invalidate.
# Ignore play counts, favorite flags, timestamps and unrelated metadata updates.
_WATCH = (
    ("artists", "name", (("'artist'", "item_id"),)),
    ("albums", "name", (("'album'", "item_id"),)),
    ("tracks", "name duration", (("'track'", "item_id"),)),
    (
        "provider_mappings",
        "media_type item_id provider_domain provider_item_id url",
        (("media_type", "item_id"),),
    ),
    (
        "external_id_lookup",
        "media_type item_id external_id_type external_id",
        (("media_type", "item_id"),),
    ),
    (
        "album_tracks",
        "track_id album_id disc_number track_number",
        (("'track'", "track_id"), ("'album'", "album_id")),
    ),
    ("track_artists", "track_id artist_id", (("'track'", "track_id"), ("'artist'", "artist_id"))),
)


class LibraryChanges:
    """One temporary change set on MA's library connection. No persistent schema changes."""

    def __init__(self, database: DatabaseConnection) -> None:
        self.db = database
        # A dependency reload can briefly overlap the outgoing provider's cleanup.
        self.table = f"mb_titles_{id(self):x}"
        self.triggers: list[str] = []

    async def install(self) -> None:
        await self.db.execute(
            f"CREATE TEMP TABLE {self.table} (kind TEXT, item_id INTEGER, label TEXT,"
            " PRIMARY KEY(kind, item_id)) WITHOUT ROWID"
        )
        for table, columns, keys in _WATCH:
            fields = columns.split()
            different = " OR ".join(f"OLD.{c} IS NOT NEW.{c}" for c in fields)
            for op, versions in (
                ("INSERT", ("NEW",)),
                ("DELETE", ("OLD",)),
                ("UPDATE", ("NEW",) if "name" in fields else ("OLD", "NEW")),
            ):
                name = f"{self.table}_{table}_{op}"
                self.triggers.append(name)
                update = " OF " + ", ".join(fields) if op == "UPDATE" else ""
                when = f" WHEN {different}" if op == "UPDATE" else ""
                # A name-only change may be the plugin's own write. Keep its
                # label only if no other edit has touched this identity.
                label = "NULL"
                if op == "UPDATE" and "name" in fields:
                    label = "NEW.name"
                    if "duration" in fields:
                        label = "CASE WHEN OLD.duration IS NEW.duration THEN NEW.name END"
                statements = []
                for version in versions:
                    for kind, field in keys:
                        source = f"{version}.media_type" if kind == "media_type" else kind
                        statements.append(
                            f"INSERT INTO {self.table} SELECT {source}, {version}.{field}, {label} "
                            f"WHERE {source} IN ('artist','album','track') "
                            "ON CONFLICT DO UPDATE SET label=NULL;"
                        )
                await self.db.execute(
                    f"CREATE TEMP TRIGGER {name} AFTER {op}{update} ON main.{table}"
                    f"{when} BEGIN {' '.join(statements)} END"
                )

    async def close(self) -> None:
        for name in self.triggers:
            await self.db.execute(f"DROP TRIGGER IF EXISTS temp.{name}")
        self.triggers.clear()
        await self.db.execute(f"DROP TABLE IF EXISTS temp.{self.table}")

    async def include_pending(self, changes: Changes) -> None:
        """Refresh startup labels without consuming edits made while scanning."""
        rows = await self.db.get_rows_from_query(
            f"SELECT kind, item_id FROM temp.{self.table}", limit=0
        )
        for row in rows:
            changes[MediaType(row["kind"])].add(row["item_id"])

    async def take(self, known: dict[Key, str]) -> Changes:
        """Consume one batch atomically. Later writes belong to the next batch."""
        changes: Changes = {kind: set() for kind in KINDS}
        async with self.db.deferred_commit():
            rows = await self.db.get_rows_from_query(
                f"DELETE FROM temp.{self.table} RETURNING kind, item_id, label", limit=0
            )
        for row in rows:
            kind = MediaType(row["kind"])
            local = ("library", kind, str(row["item_id"]))
            if row["label"] and row["label"] == known.get(local):
                continue
            changes[kind].add(row["item_id"])
        # A new ISRC can supply evidence for an existing artist and album.
        for ids in batched(changes[MediaType.TRACK], 400, strict=False):
            rows = await self.db.get_rows_from_query(
                "SELECT 'artist' AS kind, artist_id AS item_id FROM track_artists "
                "WHERE track_id IN :ids UNION SELECT 'album', album_id FROM album_tracks "
                "WHERE track_id IN :ids",
                {"ids": ids},
                limit=0,
            )
            for row in rows:
                changes[MediaType(row["kind"])].add(row["item_id"])
        return changes


async def isrc_samples(db: DatabaseConnection, kind: MediaType, ids: set[int]):
    """Read JP recording evidence for affected parents without loading other track objects."""
    if kind == MediaType.ARTIST:
        table, parent = "track_artists", "artist_id"
        solo = (
            " AND NOT EXISTS (SELECT 1 FROM track_artists other "
            "WHERE other.track_id=t.item_id AND other.artist_id!=x.artist_id)"
        )
    else:
        table, parent, solo = "album_tracks", "album_id", ""
    for batch in batched(ids, 400, strict=False):
        rows = await db.get_rows_from_query(
            f"SELECT x.{parent} AS parent, e.external_id AS code, t.duration "
            f"FROM {table} x JOIN tracks t ON x.track_id=t.item_id "
            "JOIN external_id_lookup e ON e.item_id=t.item_id AND e.media_type='track' "
            "AND e.external_id_type='isrc' "
            f"WHERE x.{parent} IN :ids AND e.external_id GLOB 'JP*' AND t.duration>0 "
            "AND NOT EXISTS (SELECT 1 FROM external_id_lookup f WHERE f.media_type='track' "
            "AND f.item_id=t.item_id AND f.external_id_type='isrc' "
            "AND f.external_id!=e.external_id) "
            "AND EXISTS (SELECT 1 FROM provider_mappings p WHERE p.media_type='track' "
            "AND p.item_id=t.item_id AND p.provider_domain='apple_music') "
            "AND NOT EXISTS (SELECT 1 FROM provider_mappings p WHERE p.media_type='track' "
            "AND p.item_id=t.item_id AND p.provider_domain!='apple_music')"
            + solo
            + " ORDER BY t.timestamp_added, t.item_id",
            {"ids": batch},
            limit=0,
        )
        for row in rows:
            yield str(row["parent"]), row["code"], row["duration"]
