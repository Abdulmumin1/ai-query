"""Public session APIs for persistent agents and agent servers."""

from __future__ import annotations

import asyncio
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, AsyncIterator, Sequence

from ai_query.agents.storage import EventLogStorage, Storage
from ai_query.types import Message

if TYPE_CHECKING:
    from ai_query.agents.agent import Agent, Content, Event
    from ai_query.agents.server.base import AgentServer
    from ai_query.agents.turn import AgentTurn, TurnOptions


_SESSION_SUFFIX = ":session"
_STATE_SUFFIX = ":state"
_MESSAGES_SUFFIX = ":messages"
_EVENT_LOG_SUFFIX = ":event_log"
_SESSION_SUFFIXES = (_SESSION_SUFFIX, _STATE_SUFFIX, _MESSAGES_SUFFIX, _EVENT_LOG_SUFFIX)
_repository_locks: dict[tuple[int, str], asyncio.Lock] = {}


@dataclass(frozen=True)
class AgentSessionSnapshot:
    """An immutable copy of one hydrated agent session."""

    id: str
    state: Any
    messages: tuple[Message, ...]
    events: tuple[Event, ...]
    created_at: float | None
    updated_at: float | None


@dataclass(frozen=True)
class AgentSessionInfo:
    """Persisted and live metadata for one session."""

    id: str
    persisted: bool
    active: bool
    state: Any
    message_count: int
    event_count: int
    created_at: float | None
    updated_at: float | None
    last_activity: float | None
    connection_count: int


@dataclass(frozen=True)
class AgentSessionPage:
    """One page from an agent server's session catalog."""

    items: tuple[AgentSessionInfo, ...]
    page: int
    page_size: int
    total: int

    @property
    def total_pages(self) -> int:
        return max(1, (self.total + self.page_size - 1) // self.page_size)


class _SessionRepository:
    """Owns the framework's persisted session key layout."""

    def __init__(self, storage: Storage, session_id: str) -> None:
        self.storage = storage
        self.id = session_id

    def _key(self, suffix: str) -> str:
        return f"{self.id}{suffix}"

    async def manifest(self) -> dict[str, Any] | None:
        value = await self.storage.get(self._key(_SESSION_SUFFIX))
        return value if isinstance(value, dict) else None

    async def has_persisted_data(self) -> bool:
        for suffix in _SESSION_SUFFIXES:
            if await self.storage.get(self._key(suffix)) is not None:
                return True
        event_storage = _event_catalog_storage(self.storage)
        return bool(
            event_storage is not None
            and await event_storage.event_count(self._key(_EVENT_LOG_SUFFIX)) > 0
        )

    async def touch(
        self,
        *,
        message_count: int | None = None,
        event_count: int | None = None,
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        lock_key = (id(self.storage), self.id)
        lock = _repository_locks.setdefault(lock_key, asyncio.Lock())
        async with lock:
            now = time.time() if timestamp is None else timestamp
            current = await self.manifest() or {}
            created_at = _number(current.get("created_at"))
            if created_at is None:
                created_at = now
            manifest = {
                "created_at": created_at,
                "updated_at": now,
                "message_count": _non_negative_int(
                    message_count,
                    fallback=_non_negative_int(current.get("message_count"), fallback=0),
                ),
                "event_count": _non_negative_int(
                    event_count,
                    fallback=_non_negative_int(current.get("event_count"), fallback=0),
                ),
            }
            await self.storage.set(self._key(_SESSION_SUFFIX), manifest)
            return manifest

    async def ensure_manifest(self) -> dict[str, Any] | None:
        manifest = await self.manifest()
        if manifest is not None:
            return manifest
        if not await self.has_persisted_data():
            return None

        state = await self.state()
        messages = await self.serialized_messages()
        event_count = await self.event_count()
        created_at = _state_timestamp(state, "created_at") or time.time()
        updated_at = _state_timestamp(state, "updated_at") or created_at
        await self.storage.set(
            self._key(_SESSION_SUFFIX),
            {
                "created_at": created_at,
                "updated_at": updated_at,
                "message_count": len(messages),
                "event_count": event_count,
            },
        )
        return await self.manifest()

    async def state(self) -> Any:
        return await self.storage.get(self._key(_STATE_SUFFIX))

    async def serialized_messages(self) -> list[dict[str, Any]]:
        value = await self.storage.get(self._key(_MESSAGES_SUFFIX))
        return value if isinstance(value, list) else []

    async def event_count(self) -> int:
        event_storage = _event_catalog_storage(self.storage)
        if event_storage is not None:
            return await event_storage.event_count(self._key(_EVENT_LOG_SUFFIX))
        value = await self.storage.get(self._key(_EVENT_LOG_SUFFIX))
        if isinstance(value, list):
            return len(value)
        manifest = await self.manifest()
        return _non_negative_int(
            manifest.get("event_count") if manifest else None,
            fallback=0,
        )

    async def info(
        self,
        *,
        active_agent: Agent[Any] | None = None,
        last_activity: float | None = None,
        connection_count: int = 0,
    ) -> AgentSessionInfo | None:
        persisted = await self.has_persisted_data()
        if active_agent is None and not persisted:
            return None

        manifest = await self.ensure_manifest() if persisted else None
        stored_state = await self.state() if persisted else None
        if active_agent is not None and active_agent._state is not None:
            state = deepcopy(active_agent._get_state_dict())
            message_count = len(active_agent.messages)
            event_count = len(active_agent._event_log)
        else:
            state = deepcopy(stored_state)
            message_count = _non_negative_int(
                manifest.get("message_count") if manifest else None,
                fallback=len(await self.serialized_messages()),
            )
            event_count = await self.event_count()

        created_at = _manifest_timestamp(manifest, "created_at")
        updated_at = _manifest_timestamp(manifest, "updated_at")
        if created_at is None:
            created_at = _state_timestamp(state, "created_at")
        if updated_at is None:
            updated_at = _state_timestamp(state, "updated_at")

        return AgentSessionInfo(
            id=self.id,
            persisted=persisted,
            active=active_agent is not None,
            state=state,
            message_count=message_count,
            event_count=event_count,
            created_at=created_at,
            updated_at=updated_at,
            last_activity=last_activity,
            connection_count=connection_count,
        )

    async def delete(self) -> None:
        await self.storage.delete(self._key(_SESSION_SUFFIX))
        await self.storage.delete(self._key(_STATE_SUFFIX))
        await self.storage.delete(self._key(_MESSAGES_SUFFIX))
        event_storage = self.storage if isinstance(self.storage, EventLogStorage) else None
        if event_storage is not None:
            await event_storage.delete_events(self._key(_EVENT_LOG_SUFFIX))
        else:
            await self.storage.delete(self._key(_EVENT_LOG_SUFFIX))

    @staticmethod
    async def discover_ids(storage: Storage) -> set[str]:
        keys = await storage.keys()
        event_storage = _event_catalog_storage(storage)
        if event_storage is not None:
            keys.extend(await event_storage.event_keys())
        session_ids: set[str] = set()
        for key in keys:
            for suffix in _SESSION_SUFFIXES:
                if key.endswith(suffix):
                    session_ids.add(key[: -len(suffix)])
                    break
        return session_ids


class AgentSession:
    """Public operations for one hydrated persistent agent conversation."""

    def __init__(self, agent: Agent[Any]) -> None:
        self._agent = agent
        self._repository = _SessionRepository(agent.storage, agent.id)

    @property
    def id(self) -> str:
        return self._agent.id

    @property
    def active_turn(self) -> AgentTurn | None:
        turn = self._agent._active_turn
        return turn if turn is not None and not turn.done else None

    async def snapshot(self) -> AgentSessionSnapshot:
        if self._agent._state is None:
            await self._agent.start()
        manifest = await self._repository.ensure_manifest()
        from ai_query.agents.agent import Event

        events = tuple(
            Event(
                id=int(record["id"]),
                type=str(record["type"]),
                data=deepcopy(record["data"]),
            )
            for record in self._agent._event_log
        )
        return AgentSessionSnapshot(
            id=self.id,
            state=deepcopy(self._agent.state),
            messages=tuple(deepcopy(self._agent.messages)),
            events=events,
            created_at=_first_timestamp(
                _manifest_timestamp(manifest, "created_at"),
                _state_timestamp(self._agent.state, "created_at"),
            ),
            updated_at=_first_timestamp(
                _manifest_timestamp(manifest, "updated_at"),
                _state_timestamp(self._agent.state, "updated_at"),
            ),
        )

    async def replace_messages(self, messages: Sequence[Message]) -> None:
        if self.active_turn is not None:
            raise RuntimeError("Cannot replace messages while a turn is active")
        copied: list[Message] = []
        for message in messages:
            if not isinstance(message, Message):
                raise TypeError("messages must contain Message instances")
            copied.append(deepcopy(message))
        self._agent._messages = copied
        await self._agent._persist_messages()

    async def clear_messages(self) -> None:
        await self.replace_messages(())

    async def replay_events(self, after_id: int = 0) -> AsyncIterator[Event]:
        async for event in self._agent.replay_events(after_id):
            yield event

    async def clear_events(self) -> None:
        await self._agent.clear_event_log()

    def turn(
        self,
        content: Content,
        *,
        options: TurnOptions | None = None,
    ) -> AgentTurn:
        from ai_query.agents.turn import AgentTurn

        if self._agent.model is None:
            raise ValueError(
                "No model provided for Agent. Please pass a model to the Agent constructor "
                "or set agent.model before calling turn()."
            )
        if self.active_turn is not None:
            raise RuntimeError("A turn is already active for this session")
        turn = AgentTurn(self._agent, content, options=options)
        self._agent._active_turn = turn
        return turn

    async def abort(self, reason: str | None = None) -> bool:
        turn = self.active_turn
        if turn is None:
            return False
        turn.abort(reason)
        return True


class AgentSessionCatalog:
    """Lists and manages persisted and active sessions owned by an AgentServer."""

    def __init__(self, server: AgentServer, storage: Storage | None = None) -> None:
        self._server = server
        self._storage = storage

    async def list(self, *, page: int = 1, page_size: int = 20) -> AgentSessionPage:
        if page < 1:
            raise ValueError("page must be at least 1")
        if page_size < 1:
            raise ValueError("page_size must be at least 1")

        infos = await self._all_infos()
        infos.sort(
            key=lambda info: (
                info.updated_at or info.created_at or 0.0,
                info.id,
            ),
            reverse=True,
        )
        start = (page - 1) * page_size
        return AgentSessionPage(
            items=tuple(infos[start : start + page_size]),
            page=page,
            page_size=page_size,
            total=len(infos),
        )

    async def get(self, session_id: str) -> AgentSessionInfo | None:
        active_meta = self._server._agents.get(session_id)
        storages = self._storages()
        if active_meta is not None and all(
            storage is not active_meta.agent.storage for storage in storages
        ):
            storages.append(active_meta.agent.storage)
        for storage in storages:
            info = await _SessionRepository(storage, session_id).info(
                active_agent=active_meta.agent if active_meta is not None else None,
                last_activity=active_meta.last_activity if active_meta is not None else None,
                connection_count=(
                    active_meta.connection_count if active_meta is not None else 0
                ),
            )
            if info is not None:
                return info
        return None

    async def evict(self, session_id: str) -> bool:
        if session_id not in self._server._agents:
            return False
        await self._server.evict(session_id)
        return True

    async def delete(self, session_id: str) -> bool:
        active_meta = self._server._agents.get(session_id)
        active_storage = active_meta.agent.storage if active_meta is not None else None
        existed = await self.get(session_id) is not None
        if active_meta is not None:
            await self._server.evict(session_id)
        storages = self._storages()
        if active_storage is not None and all(
            storage is not active_storage for storage in storages
        ):
            storages.append(active_storage)
        for storage in storages:
            await _SessionRepository(storage, session_id).delete()
        return existed

    def _storages(self) -> list[Storage]:
        storages: list[Storage] = []
        if self._storage is not None:
            storages.append(self._storage)
        for meta in self._server._agents.values():
            storage = meta.agent.storage
            if all(existing is not storage for existing in storages):
                storages.append(storage)
        return storages

    async def _all_infos(self) -> list[AgentSessionInfo]:
        storages = self._storages()
        ids_by_storage: list[tuple[Storage, set[str]]] = []
        known_ids: set[str] = set()
        for storage in storages:
            ids = await _SessionRepository.discover_ids(storage)
            ids_by_storage.append((storage, ids))
            known_ids.update(ids)
        known_ids.update(self._server._agents)

        infos: list[AgentSessionInfo] = []
        for session_id in known_ids:
            active_meta = self._server._agents.get(session_id)
            candidate_storages = [
                storage for storage, ids in ids_by_storage if session_id in ids
            ]
            if active_meta is not None and all(
                storage is not active_meta.agent.storage
                for storage in candidate_storages
            ):
                candidate_storages.insert(0, active_meta.agent.storage)
            if not candidate_storages:
                continue
            info = await _SessionRepository(candidate_storages[0], session_id).info(
                active_agent=active_meta.agent if active_meta is not None else None,
                last_activity=active_meta.last_activity if active_meta is not None else None,
                connection_count=(
                    active_meta.connection_count if active_meta is not None else 0
                ),
            )
            if info is not None:
                infos.append(info)
        return infos


class _EventCatalogStorage:
    async def event_keys(self) -> list[str]: ...

    async def event_count(self, key: str) -> int: ...


def _event_catalog_storage(storage: Storage) -> _EventCatalogStorage | None:
    if callable(getattr(storage, "event_keys", None)) and callable(
        getattr(storage, "event_count", None)
    ):
        return storage  # type: ignore[return-value]
    return None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _non_negative_int(value: Any, *, fallback: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return fallback
    return value


def _manifest_timestamp(manifest: dict[str, Any] | None, key: str) -> float | None:
    return _number(manifest.get(key)) if manifest else None


def _state_timestamp(state: Any, key: str) -> float | None:
    return _number(state.get(key)) if isinstance(state, dict) else None


def _first_timestamp(*values: float | None) -> float | None:
    return next((value for value in values if value is not None), None)
