"""Share MusicBrainz candidates across requests without sharing media or users."""

from __future__ import annotations

import asyncio
from collections import Counter, OrderedDict
from collections.abc import Awaitable, Callable
from itertools import batched
from time import monotonic, time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from music_assistant.mass import MusicAssistant
    from music_assistant.providers.musicbrainz.api_client import MusicBrainzAPIClient

type Fetch = Callable[[tuple[str, ...]], Awaitable[dict[str, Any]]]
type Key = tuple[str, str]

# One SQLite read at first use, then one write per fetched batch. Rotating slots
# bound both storage and restart cost, even for arbitrarily large libraries.
_PROVIDER = "musicbrainz_original_titles.evidence.v1"
_SLOTS = 256
_CAPACITY = 4096
_TTL = 86400
_NEGATIVE_TTL = 3600


class EvidenceClient:
    """Coalesce by identifier and leave transport, rate limits and retries to MA."""

    def __init__(self, client: MusicBrainzAPIClient, mass: MusicAssistant) -> None:
        self.client = client
        self.logger = client.logger
        self._cache = getattr(mass, "cache", None)
        self._slots = 0
        self._loaded = self._cache is None
        self._lock = asyncio.Lock()
        self._values: OrderedDict[Key, tuple[float, Any]] = OrderedDict()
        self._failures: OrderedDict[Key, tuple[float, float]] = OrderedDict()
        self._pending: dict[str, list[str]] = {}
        self._inflight: dict[Key, asyncio.Future] = {}
        self._tasks: set[asyncio.Task] = set()
        self._closed = False
        # Lookups that returned without some identifiers. Lets a scan retry soon.
        self.incomplete = 0
        self.stats: Counter[str] = Counter()

    def close(self) -> None:
        self._closed = True
        for task in self._tasks:
            task.cancel()
        for future in self._inflight.values():
            future.cancel()
        self._inflight.clear()
        self._pending.clear()

    def _remember(self, kind: str, created: float, rows: dict[str, Any]) -> None:
        now = time()
        for identifier, value in rows.items():
            expires = created + (_TTL if value else _NEGATIVE_TTL)
            if expires <= now:
                continue
            key = kind, identifier
            self._values[key] = (expires, value)
            self._values.move_to_end(key)
            if len(self._values) > _CAPACITY:
                self._values.popitem(last=False)

    async def _restore(self) -> None:
        async with self._lock:
            if self._loaded:
                return
            try:
                batches = await self._cache.get_all(provider=_PROVIDER)
                for seq, kind, created, rows in sorted(batches.values(), key=lambda row: row[0]):
                    self._slots = seq + 1
                    self._remember(kind, created, rows)
            except Exception:
                # The optional persistent cache must never prevent live lookups.
                self.logger.debug("Could not restore MusicBrainz evidence", exc_info=True)
            self._loaded = True

    async def _save(self, kind: str, created: float, rows: dict[str, Any]) -> None:
        if self._cache is None:
            return
        slot = self._slots
        self._slots += 1
        try:
            await self._cache.set(
                key=str(slot % _SLOTS),
                data=[slot, kind, created, rows],
                provider=_PROVIDER,
                expiration=_TTL,
            )
        except Exception:
            self.logger.debug("Could not persist MusicBrainz evidence", exc_info=True)

    def _cooling(self, key: Key) -> bool:
        if self._closed:
            raise asyncio.CancelledError
        return key in self._failures and self._failures[key][0] > monotonic()

    def _failed(self, key: Key, error: Exception) -> None:
        _, previous = self._failures.get(key, (0, 0))
        delay = min(300, max(5, previous * 2))
        wait = getattr(error, "backoff_time", None)
        if isinstance(wait, (int, float)):
            delay = max(delay, wait)
        self._failures[key] = monotonic() + delay, delay
        self._failures.move_to_end(key)
        if len(self._failures) > _CAPACITY:
            self._failures.popitem(last=False)

    async def get_data(self, endpoint: str, **params: str) -> Any:
        """For single-edition details MA already caches and joins identical calls."""
        key = ("detail", repr((endpoint, sorted(params.items()))))
        if self._cooling(key):
            self.stats["cooldown"] += 1
            self.incomplete += 1
            raise TimeoutError("MusicBrainz lookup cooling down")
        try:
            result = await self.client.get_data(endpoint, **params)
        except Exception as error:
            self._failed(key, error)
            self.stats["failures"] += 1
            self.incomplete += 1
            raise
        self._failures.pop(key, None)
        return result

    async def lookup(
        self, kind: str, identifiers: tuple[str, ...], limit: int, fetch: Fetch
    ) -> dict[str, Any]:
        """Join in-flight keys, then schedule just the missing identifiers.

        Return what is known. An identifier that failed or is cooling down is
        omitted: callers must treat an absent key as unknown, never as a miss.
        One failing identifier never fails the others.
        """
        if self._closed:
            raise asyncio.CancelledError
        if not self._loaded:
            await self._restore()
        rows = {}
        waiting = {}
        for identifier in dict.fromkeys(identifiers):
            key = kind, identifier
            if (entry := self._values.get(key)) and entry[0] > time():
                self.stats["hits"] += 1
                self._values.move_to_end(key)
                rows[identifier] = entry[1]
                continue
            if key in self._inflight:
                self.stats["shared"] += 1
            elif self._cooling(key):
                self.stats["cooldown"] += 1
                self.incomplete += 1
                continue
            else:
                self._inflight[key] = asyncio.get_running_loop().create_future()
                queued = self._pending.setdefault(kind, [])
                queued.append(identifier)
                if len(queued) == 1:
                    task = asyncio.create_task(self._flush(kind, limit, fetch))
                    self._tasks.add(task)
                    task.add_done_callback(self._tasks.discard)
            waiting[identifier] = self._inflight[key]

        if waiting:
            self.stats["peak"] = max(self.stats["peak"], len(self._inflight))
            # A skipped track or disconnected client must not cancel others' work.
            values = await asyncio.gather(
                *(asyncio.shield(f) for f in waiting.values()), return_exceptions=True
            )
            for identifier, value in zip(waiting, values, strict=True):
                if isinstance(value, asyncio.CancelledError):
                    raise value  # Only close() cancels a shared lookup.
                if isinstance(value, BaseException):
                    self.incomplete += 1
                else:
                    rows[identifier] = value
        return rows

    async def _flush(self, kind: str, limit: int, fetch: Fetch) -> None:
        """Gather same-turn calls. The creating task carries MA's request priority."""
        keys = sorted(self._pending.pop(kind))
        for ids in batched(keys, limit, strict=False):
            try:
                self.stats["batches"] += 1
                rows = await fetch(ids)
                if rows:
                    created = time()
                    self._remember(kind, created, rows)
                    await self._save(kind, created, rows)
            except Exception as error:
                self.stats["failures"] += 1
                rows, failure = {}, error
            else:
                # A fetch omits identifiers it could not settle, such as an
                # overflowing search. Only those cool down.
                failure = ValueError("MusicBrainz lookup left identifier unresolved")
            for identifier in ids:
                key = kind, identifier
                future = self._inflight.pop(key)
                if identifier in rows:
                    self._failures.pop(key, None)
                    future.set_result(rows[identifier])
                else:
                    self._failed(key, failure)
                    future.set_exception(failure)
                    # The last consumer may already have gone away.
                    future.exception()
