"""Reload album listings that Music Assistant kept from before the release."""

from __future__ import annotations

import asyncio
from time import monotonic
from typing import TYPE_CHECKING, Any

from music_assistant_models.enums import MediaType
from music_assistant_models.errors import ProviderUnavailableError
from music_assistant_models.media_items import ItemMapping, Track

from .lookups import LOOKUP_ERRORS
from .presentation import APPLE
from .tracks import album_from_url

try:
    from music_assistant.controllers.music.listing_cache import invalidate_listings
except ImportError:  # Music Assistant 2.10 does not keep assembled pages.
    invalidate_listings = None

if TYPE_CHECKING:
    import logging
    from collections.abc import Awaitable, Callable, Sequence

    from music_assistant.mass import MusicAssistant
    from music_assistant_models.media_items import Album

    type Read = Callable[[], Awaitable[Sequence[Any]]]
    type Source = tuple[str, str]  # An Apple Music account and one of its album IDs.

RELOAD_INTERVAL = 3600
RETRY_INTERVAL = 60
RELOAD_LIMIT = 30
RELOAD_WAIT = 3.0


def unreleased(row: Any) -> bool:
    """Apple Music lists a track without a duration, and unplayable, until its release.

    This includes library tracks: MA's library sync reads the same list of the album.
    """
    return (
        isinstance(row, Track)
        and not row.duration
        and {link.provider_domain for link in row.provider_mappings} == {APPLE}
    )


def _released(rows: Sequence[Track]) -> list[tuple[float, bool]]:
    return [(row.duration, row.available) for row in rows]


class AlbumReloads:
    """Refresh Apple's own list only. Music Assistant otherwise keeps it for 30 days.

    Refreshing the whole album page instead would let one failed request hide the
    tracks of a saved album, and mark that album as gone in the library.
    """

    def __init__(self, mass: MusicAssistant, logger: logging.Logger) -> None:
        self.mass = mass
        self.logger = logger
        self.closed = False
        self.loaded = 0  # How many reloads have succeeded so far.
        self.tasks: dict[Source, asyncio.Task[None]] = {}
        self.due: dict[Source, float] = {}

    async def reload(self, rows: Sequence[Any], read: Read, loaded: int) -> Sequence[Any]:
        """Ask for the unreleased tracks again, and read the page again if a list arrived.

        ``loaded`` is the count from before the rows were read. Another request may have
        reloaded the album since.
        """
        albums = {
            (link.provider_instance, album_id): row.album
            for row in rows
            if unreleased(row)
            for link in row.provider_mappings
            if (album_id := album_from_url(link.url, link.item_id))
        }
        tasks = [task for key, album in albums.items() if (task := self._task(key, album))]
        try:
            async with asyncio.timeout(RELOAD_WAIT):
                if tasks:
                    await asyncio.wait(tasks)
                if self.loaded != loaded:
                    return await read()
        except TimeoutError:
            self.logger.debug("Album reload is late. It still serves the next view.")
        except Exception:
            self.logger.warning("Unable to read a reloaded album", exc_info=True)
        return rows

    def _task(
        self, source: Source, album: Album | ItemMapping | None
    ) -> asyncio.Task[None] | None:
        task = self.tasks.get(source)
        if task is None and not self.closed and self.due.get(source, 0) <= monotonic():
            task = self.tasks[source] = asyncio.create_task(self._refresh(source, album))
            task.add_done_callback(lambda _: self.tasks.pop(source, None))
        return task

    async def _refresh(self, source: Source, album: Album | ItemMapping | None) -> None:
        wait = RETRY_INTERVAL
        try:
            async with asyncio.timeout(RELOAD_LIMIT):
                await self._load(*source)
                await self._drop_pages(source, album)
            wait = RELOAD_INTERVAL
            self.loaded += 1
        except LOOKUP_ERRORS as error:
            self.logger.debug("Album reload failed (%s)", type(error).__name__)
        except Exception:
            self.logger.warning("Unable to reload an album", exc_info=True)
        now = monotonic()
        self.due = {key: end for key, end in self.due.items() if end > now} | {source: now + wait}

    async def _load(self, instance: str, album_id: str) -> None:
        if (provider := self.mass.get_provider(instance)) is None:
            raise ProviderUnavailableError(f"{instance} is not available")
        async with self.mass.cache.handle_refresh(True):
            fresh = await provider.get_album_tracks(album_id)
        # Music Assistant stores the answer in a background task. Until then, a page
        # would still be assembled from the earlier list.
        while _released(await provider.get_album_tracks(album_id)) != _released(fresh):
            await asyncio.sleep(0.02)
        # The details of a track opened before the release are kept for 30 days as well.
        # Leave valid ones alone: the play history finds its titles through them.
        for track in fresh:
            key = f"get_track.{track.item_id}"
            kept = await self.mass.cache.get(key, provider=instance) if track.duration else None
            if kept and not kept.get("duration"):
                await self.mass.cache.delete(key, provider=instance)

    async def _drop_pages(self, source: Source, album: Album | ItemMapping | None) -> None:
        """Music Assistant 2.11 keeps an assembled page for 15 minutes."""
        if invalidate_listings is None:
            return
        instance, album_id = source
        catalog = ItemMapping(
            media_type=MediaType.ALBUM, item_id=album_id, provider=instance, name=album_id
        )
        # The tracks of a saved album refer to its library entry.
        for reference in (catalog, album):
            if reference:
                await invalidate_listings(self.mass, reference)

    def close(self) -> None:
        self.closed = True
        for task in self.tasks.values():
            task.cancel()
