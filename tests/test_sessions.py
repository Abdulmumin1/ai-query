from __future__ import annotations

import pytest

from ai_query.agents import Agent, AgentServer, MemoryStorage, SQLiteStorage
from ai_query.model import LanguageModel
from ai_query.types import AbortError, Message
from tests.conftest import MockProvider


@pytest.mark.asyncio
async def test_hydrated_session_snapshots_and_edits_public_state() -> None:
    class EventAgent(Agent):
        enable_event_log = True

    storage = MemoryStorage()
    agent = EventAgent(
        "session-1",
        storage=storage,
        initial_state={"created_at": 10.0, "value": 1},
    )
    await agent.start()
    await agent.set_state({"created_at": 10.0, "value": 2})
    await agent.session.replace_messages(
        [Message(role="user", content="hello"), Message(role="assistant", content="hi")]
    )
    await agent.emit("status", {"running": True})

    snapshot = await agent.session.snapshot()

    assert snapshot.id == "session-1"
    assert snapshot.state == {"created_at": 10.0, "value": 2}
    assert [message.content for message in snapshot.messages] == ["hello", "hi"]
    assert [(event.id, event.type, event.data) for event in snapshot.events] == [
        (1, "state", {"state": {"created_at": 10.0, "value": 2}}),
        (2, "status", {"running": True}),
    ]
    assert snapshot.created_at is not None

    agent.messages[0].content = "mutated"
    agent._event_log[0]["data"]["state"]["value"] = 999
    assert snapshot.messages[0].content == "hello"
    assert snapshot.events[0].data["state"]["value"] == 2

    await agent.session.clear_messages()
    await agent.session.clear_events()
    assert agent.messages == []
    assert [event async for event in agent.session.replay_events()] == []
    await agent.stop()


@pytest.mark.asyncio
async def test_session_owns_active_turn_abort_and_stable_steering() -> None:
    model = LanguageModel(provider=MockProvider(), model_id="mock-model")
    agent = Agent("turn-session", storage=MemoryStorage(), model=model)
    await agent.start()

    turn = agent.session.turn("start")
    assert agent.session.active_turn is turn
    assert turn.signal.aborted is False

    first = await turn.steer("first")
    second = await turn.steer("second")
    assert [entry.id for entry in turn.pending_steering] == [first.id, second.id]
    assert await turn.cancel_steering(first.id) is True
    assert await turn.cancel_steering(first.id) is False
    assert [entry.message.content for entry in turn.pending_steering] == ["second"]

    with pytest.raises(RuntimeError, match="turn is active"):
        await agent.session.replace_messages([])
    with pytest.raises(RuntimeError, match="already active"):
        agent.turn("overlap")

    result = await turn.result()
    assert result.text == "Mock stream response"
    assert agent.session.active_turn is None
    assert turn.done is True

    aborted = agent.turn("abort me")
    assert await agent.session.abort("user stopped") is True
    with pytest.raises(AbortError):
        await aborted.result()
    assert aborted.signal.reason == "user stopped"
    assert agent.session.active_turn is None
    assert await agent.session.abort() is False
    await agent.stop()


@pytest.mark.asyncio
async def test_server_session_catalog_lists_legacy_and_active_sqlite_sessions(
    tmp_path,
) -> None:
    storage = SQLiteStorage(str(tmp_path / "sessions.db"))

    class StoredAgent(Agent):
        enable_event_log = True

        def __init__(self, agent_id: str):
            super().__init__(agent_id, storage=storage, initial_state={"kind": "active"})

    await storage.set(
        "legacy:state",
        {"kind": "legacy", "created_at": 10.0, "updated_at": 20.0},
    )
    await storage.set(
        "legacy:messages",
        [Message(role="user", content="old").to_dict()],
    )
    await storage.append_event(
        "legacy:event_log",
        {"id": 1, "type": "status", "data": {"old": True}},
    )

    server = AgentServer(StoredAgent, session_storage=storage)
    active = server.get_or_create("active")
    await active.start()
    await active.set_state({"kind": "active", "created_at": 30.0, "updated_at": 40.0})
    await active.session.replace_messages(
        [
            Message(role="user", content="new"),
            Message(role="assistant", content="answer"),
        ]
    )
    await active.emit("status", {"running": True})
    server._agents["active"].connection_count = 2
    server._agents["active"].last_activity = 50.0

    page = await server.sessions.list(page=1, page_size=10)

    assert page.total == 2
    assert page.total_pages == 1
    by_id = {info.id: info for info in page.items}
    assert by_id["active"].active is True
    assert by_id["active"].persisted is True
    assert by_id["active"].state["kind"] == "active"
    assert by_id["active"].message_count == 2
    assert by_id["active"].event_count == 2
    assert by_id["active"].last_activity == 50.0
    assert by_id["active"].connection_count == 2
    assert by_id["legacy"].active is False
    assert by_id["legacy"].state["kind"] == "legacy"
    assert by_id["legacy"].message_count == 1
    assert by_id["legacy"].event_count == 1
    assert await storage.get("legacy:session") is not None

    assert await server.sessions.evict("active") is True
    assert "active" not in server.list_agents()
    assert (await server.sessions.get("active")).active is False  # type: ignore[union-attr]
    assert await server.sessions.delete("legacy") is True
    assert await server.sessions.get("legacy") is None
    assert await server.sessions.delete("missing") is False
    storage.close()


@pytest.mark.asyncio
async def test_server_catalog_lists_active_sessions_without_shared_storage() -> None:
    class MemoryAgent(Agent):
        def __init__(self, agent_id: str):
            super().__init__(agent_id, storage=MemoryStorage())

    server = AgentServer(MemoryAgent)
    agent = server.get_or_create("memory")
    await agent.start()

    page = await server.sessions.list()

    assert [info.id for info in page.items] == ["memory"]
    assert page.items[0].active is True
    assert page.items[0].persisted is False
    await server.evict("memory")
