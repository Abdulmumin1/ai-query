"""Agent module for building stateful AI agents."""

from __future__ import annotations

from importlib import import_module

__all__ = [
    # Core
    "Agent",
    "Event",
    "AgentEventHandler",
    "action",
    "AgentHooks",
    "BeforeStepContext",
    "AfterStepContext",
    "BeforeToolCallContext",
    "AfterToolCallContext",
    "BeforeToolCallResult",
    "AfterToolCallResult",
    "AgentTurn",
    "TurnEvent",
    "TurnOptions",
    "TurnResult",
    "SteeringEntry",
    "turn_event_from_dict",
    "turn_event_to_dict",
    "RetryPolicy",
    "AgentSession",
    "AgentSessionSnapshot",
    "AgentSessionInfo",
    "AgentSessionPage",
    "AgentSessionCatalog",
    # Storage
    "Storage",
    "EventLogStorage",
    "MemoryStorage",
    "SQLiteStorage",
    # Multi-agent server
    "AgentServer",
    "AgentServerConfig",
    # WebSocket
    "Connection",
    "ConnectionContext",
]


_EXPORTS: dict[str, tuple[str, str]] = {
    "Agent": ("ai_query.agents.agent", "Agent"),
    "Event": ("ai_query.agents.agent", "Event"),
    "AgentEventHandler": ("ai_query.agents.agent", "AgentEventHandler"),
    "action": ("ai_query.agents.agent", "action"),
    "AgentHooks": ("ai_query.agents.hooks", "AgentHooks"),
    "BeforeStepContext": ("ai_query.agents.hooks", "BeforeStepContext"),
    "AfterStepContext": ("ai_query.agents.hooks", "AfterStepContext"),
    "BeforeToolCallContext": ("ai_query.agents.hooks", "BeforeToolCallContext"),
    "AfterToolCallContext": ("ai_query.agents.hooks", "AfterToolCallContext"),
    "BeforeToolCallResult": ("ai_query.types", "BeforeToolCallResult"),
    "AfterToolCallResult": ("ai_query.types", "AfterToolCallResult"),
    "AgentTurn": ("ai_query.agents.turn", "AgentTurn"),
    "TurnEvent": ("ai_query.agents.turn", "TurnEvent"),
    "TurnOptions": ("ai_query.agents.turn", "TurnOptions"),
    "TurnResult": ("ai_query.agents.turn", "TurnResult"),
    "SteeringEntry": ("ai_query.agents.turn", "SteeringEntry"),
    "turn_event_from_dict": ("ai_query.agents.turn_codec", "turn_event_from_dict"),
    "turn_event_to_dict": ("ai_query.agents.turn_codec", "turn_event_to_dict"),
    "RetryPolicy": ("ai_query.types", "RetryPolicy"),
    "AgentSession": ("ai_query.agents.session", "AgentSession"),
    "AgentSessionSnapshot": ("ai_query.agents.session", "AgentSessionSnapshot"),
    "AgentSessionInfo": ("ai_query.agents.session", "AgentSessionInfo"),
    "AgentSessionPage": ("ai_query.agents.session", "AgentSessionPage"),
    "AgentSessionCatalog": ("ai_query.agents.session", "AgentSessionCatalog"),
    "Storage": ("ai_query.agents.storage", "Storage"),
    "EventLogStorage": ("ai_query.agents.storage", "EventLogStorage"),
    "MemoryStorage": ("ai_query.agents.storage", "MemoryStorage"),
    "SQLiteStorage": ("ai_query.agents.storage", "SQLiteStorage"),
    "AgentServer": ("ai_query.agents.server", "AgentServer"),
    "AgentServerConfig": ("ai_query.agents.server", "AgentServerConfig"),
    "Connection": ("ai_query.agents.websocket", "Connection"),
    "ConnectionContext": ("ai_query.agents.websocket", "ConnectionContext"),
}


def __getattr__(name: str) -> object:
    try:
        module_name, attr_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
