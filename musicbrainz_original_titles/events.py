"""Apply the same display names to already-authorized WebSocket notifications."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import wraps
from typing import TYPE_CHECKING, Any

from music_assistant_models.enums import EventType
from music_assistant_models.event import MassEvent

if TYPE_CHECKING:
    from .catalog import CatalogDisplay


LIVE = {
    EventType.QUEUE_ADDED,
    EventType.QUEUE_UPDATED,
    EventType.QUEUE_ITEMS_UPDATED,
    EventType.PLAYER_ADDED,
    EventType.PLAYER_UPDATED,
}
UPDATES = {EventType.QUEUE_UPDATED, EventType.PLAYER_UPDATED}


class LiveDisplay:
    """Leave internal events, player commands and the playback queue untouched."""

    def __init__(self, view: CatalogDisplay) -> None:
        self.view = view
        self.server = view.mass.webserver
        self.original = self.server.register_websocket_client
        self.tasks: dict[tuple, asyncio.Task] = {}

    def install(self) -> None:
        @wraps(self.original)
        def register(client):
            self.original(client)
            self.attach(client)

        self.register = register
        self.server.register_websocket_client = register
        for client in self.server.clients:
            self.attach(client)

    def attach(self, client: Any) -> None:
        send = getattr(client, "_send_message_sync", None)
        if not send or getattr(send, "display_owner", None) is self:
            return

        @wraps(send)
        def display(message):
            if isinstance(message, MassEvent) and message.event in LIVE:
                try:
                    data = self.view.names.render(message.data)
                    if message.event in UPDATES:
                        self._schedule(client, message, send)
                    if data is not message.data:
                        message = replace(message, data=data)
                except Exception:
                    self.view.logger.warning("Unable to localize playback event", exc_info=True)
            send(message)

        display.display_owner = self
        client._send_message_sync = display

    def _schedule(self, client, message: MassEvent, send) -> None:
        # Send playback changes immediately. Only the most recent event for each
        # client and player may be refreshed after a cold MusicBrainz lookup.
        slot = (client, message.event, message.object_id)
        if previous := self.tasks.pop(slot, None):
            previous.cancel()
        names = self.view.names
        if not any(names.needs_lookup(item) for item in names.media(message.data)):
            return
        user = client._authenticated_user

        async def refresh():
            try:
                data = await self.view.format(message.data)
                if (
                    self.tasks.get(slot) is asyncio.current_task()
                    and data is not message.data
                    and client in self.server.clients
                    and client._authenticated_user is user
                    and user is not None
                    and (
                        not user.player_filter
                        or message.object_id in user.player_filter
                        or message.object_id == client._sendspin_player_id
                    )
                ):
                    send(replace(message, data=data))
            finally:
                if self.tasks.get(slot) is asyncio.current_task():
                    del self.tasks[slot]

        self.tasks[slot] = asyncio.create_task(refresh())

    def uninstall(self) -> None:
        if self.server.register_websocket_client is self.register:
            self.server.register_websocket_client = self.original
        for client in self.server.clients:
            send = getattr(client, "_send_message_sync", None)
            if getattr(send, "display_owner", None) is self:
                client._send_message_sync = send.__wrapped__
        for task in self.tasks.values():
            task.cancel()
        self.tasks.clear()
