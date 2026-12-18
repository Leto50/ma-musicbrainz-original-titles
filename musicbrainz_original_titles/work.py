"""Bound the lifetime and concurrency of display enrichment independently of readers."""

from __future__ import annotations

import asyncio
from collections import Counter
from itertools import batched
from typing import TYPE_CHECKING

from music_assistant_models.media_items import ItemMapping, Track

from .lookups import LOOKUP_ERRORS, request_priority

if TYPE_CHECKING:
    from .catalog import CatalogDisplay
    from .presentation import Pending

PAGE_SIZE = 96
MAX_JOBS = 48
WORKERS = 3
WORK_TIMEOUT = 60.0


def signature(pending: Pending, artist_id: str | None = None) -> tuple:
    """A complete track must not join an earlier, incomplete history lookup."""
    return artist_id, frozenset(
        (key, isinstance(row, ItemMapping), bool(isinstance(row, Track) and row.duration and row.external_ids))
        for key, row in pending.items()
    )


class DisplayWork:
    """Keep small, shared batches. Reserve a worker and queue space for playback."""

    def __init__(self, view: CatalogDisplay) -> None:
        self.view = view
        self.jobs: dict[tuple, asyncio.Future] = {}
        self.waiting: dict[tuple, tuple[Pending, str | None]] = {}
        self.playback: dict[tuple, tuple[Pending, str | None]] = {}
        self.workers: set[asyncio.Task] = set()
        self.stats: Counter[str] = Counter()
        self.closed = False

    def submit(
        self,
        pending: Pending,
        artist_id: str | None = None,
        *,
        live: bool = False,
        created: set[asyncio.Future] | None = None,
    ) -> set[asyncio.Future]:
        """Return every job covering these rows. Collect only new ones in ``created``."""
        if self.closed:
            return set()
        results = set()
        for batch in batched(pending.items(), PAGE_SIZE):
            rows = dict(batch)
            key = signature(rows, artist_id)
            if key in self.jobs:
                self.stats["shared"] += 1
                if live and key in self.waiting:
                    self.playback[key] = self.waiting.pop(key)
            elif len(self.jobs) < MAX_JOBS + (WORKERS if live else 0):
                self.jobs[key] = asyncio.get_running_loop().create_future()
                queue = self.playback if live else self.waiting
                queue[key] = rows, artist_id
                self.stats["batches"] += 1
                self.stats["peak"] = max(self.stats["peak"], len(self.jobs))
                if created is not None:
                    created.add(self.jobs[key])
            else:
                # A later read can retry. Never manufacture a cached miss here.
                self.stats["deferred"] += 1
                continue
            results.add(self.jobs[key])
        self._start()
        return results

    def _start(self) -> None:
        while self.playback or self.waiting:
            if len(self.workers) >= WORKERS + bool(self.playback):
                return
            priority = "HIGH" if self.playback else "NORMAL"
            queue = self.playback or self.waiting
            key = next(iter(queue))
            rows, artist_id = queue.pop(key)
            # A job can start from another reader's or a background sync's
            # context. Never inherit the priority that happens to be set there.
            with request_priority(priority):
                task = asyncio.create_task(self._run(key, rows, artist_id))
            self.workers.add(task)
            task.add_done_callback(self._finished)

    def _finished(self, task: asyncio.Task) -> None:
        self.workers.discard(task)
        if not self.closed:
            self._start()

    async def _run(self, key: tuple, rows: Pending, artist_id: str | None) -> None:
        try:
            async with asyncio.timeout(WORK_TIMEOUT):
                await self.view.prepare(rows, artist_id)
        except LOOKUP_ERRORS as error:
            self.stats["errors"] += 1
            self.view.logger.debug("Display lookup interrupted (%s)", type(error).__name__)
        except Exception:
            self.stats["errors"] += 1
            self.view.logger.warning("Unable to resolve catalog names", exc_info=True)
        finally:
            if (done := self.jobs.pop(key, None)) is not None:
                done.set_result(None)

    def close(self) -> None:
        self.closed = True
        self.waiting.clear()
        self.playback.clear()
        for task in self.workers:
            task.cancel()
        for job in self.jobs.values():
            job.cancel()
        self.jobs.clear()
