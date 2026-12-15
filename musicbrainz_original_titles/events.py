"""Apply the same display names to already-authorized WebSocket notifications."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import wraps
from typing import TYPE_CHECKING, Any

from music_assistant.models.player import Player as LivePlayer
from music_assistant_models.enums import EventType
from music_assistant_models.event import MassEvent

if TYPE_CHECKING:
    from .catalog import CatalogDisplay
    from .presentation import Pending


# Only playback updates can trigger a deferred refresh. Every event can reuse
# known names once Music Assistant has filtered it for this client.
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
            if isinstance(message, MassEvent):
                try:
                    # Regular PLAYER_UPDATED events carry the live controller.
                    # Its to_dict() would serialize the unformatted state after
                    # this hook. Snapshot it now, also for the deferred refresh.
                    if isinstance(message.data, LivePlayer):
                        message = replace(message, data=message.data.state)
                    pending: Pending | None = {} if message.event in UPDATES else None
                    data = self.view.names.render(message.data, pending)
                    if pending is not None:
                        self._schedule(client, message, send, pending)
                    if data is not message.data:
                        message = replace(message, data=data)
                except Exception:
                    self.view.logger.warning("Unable to localize media event", exc_info=True)
            send(message)

        display.display_owner = self
        client._send_message_sync = display

    def _schedule(self, client, message: MassEvent, send, pending: Pending) -> None:
        # Send playback changes immediately. Only the most recent event for each
        # client and player may be refreshed after a cold MusicBrainz lookup.
        slot = (client, message.event, message.object_id)
        if previous := self.tasks.pop(slot, None):
            previous.cancel()
        if not pending:
            return
        user = client._authenticated_user

        async def refresh():
            try:
                data = await self.view.resolve(message.data, pending)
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
