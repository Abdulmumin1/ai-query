import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ai_query.agents import Agent, AgentServer, MemoryStorage
from ai_query.agents.server import AgentServerConfig
from ai_query.agents.server.handlers import ServerHandlers


@pytest.mark.asyncio
async def test_idle_eviction_skips_active_mailbox_invocation() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingAgent(Agent):
        def __init__(self, id: str):
            super().__init__(id, storage=MemoryStorage())

        async def handle_invoke(self, payload):
            started.set()
            await release.wait()
            return {"done": True}

    server = AgentServer(BlockingAgent, config=AgentServerConfig(idle_timeout=300))
    child = server.get_or_create("child")
    await child.start()
    result = asyncio.get_running_loop().create_future()
    child.enqueue("invoke", {}, future=result)
    await started.wait()

    server._agents["child"].last_activity = 0
    await server._evict_idle_agents(now=301)

    assert "child" in server.list_agents()
    assert child.is_busy is True
    assert server.is_agent_busy("child") is True

    release.set()
    assert await result == {"done": True}
    server._agents["child"].last_activity = 0
    await server._evict_idle_agents(now=301)
    assert "child" not in server.list_agents()


@pytest.mark.asyncio
async def test_idle_eviction_skips_active_http_request() -> None:
    server = AgentServer(Agent, config=AgentServerConfig(idle_timeout=300))
    server.get_or_create("active-request")
    server._agents["active-request"].last_activity = 0

    async with server.track_request("active-request"):
        server._agents["active-request"].last_activity = 0
        await server._evict_idle_agents(now=301)
        assert "active-request" in server.list_agents()
        assert server.is_agent_busy("active-request") is True

    server._agents["active-request"].last_activity = 0
    await server._evict_idle_agents(now=301)
    assert "active-request" not in server.list_agents()


@pytest.mark.asyncio
async def test_invoke_handler_tracks_request_until_response_finishes() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingAgent(Agent):
        async def handle_invoke(self, payload):
            started.set()
            await release.wait()
            return payload

    server = AgentServer(BlockingAgent, config=AgentServerConfig(idle_timeout=300))
    request = SimpleNamespace(
        match_info={"agent_id": "http-agent"},
        json=AsyncMock(return_value={"payload": {"value": 1}}),
    )
    response = asyncio.create_task(ServerHandlers(server).handle_invoke(request))
    await started.wait()
    server._agents["http-agent"].last_activity = 0

    await server._evict_idle_agents(now=301)

    assert "http-agent" in server.list_agents()
    assert server._agents["http-agent"].active_requests == 1
    release.set()
    await response
    assert server._agents["http-agent"].active_requests == 0
    await server.evict("http-agent")


@pytest.mark.asyncio
async def test_idle_eviction_removes_truly_idle_agent() -> None:
    server = AgentServer(Agent, config=AgentServerConfig(idle_timeout=300))
    server.get_or_create("idle")
    server._agents["idle"].last_activity = 0

    await server._evict_idle_agents(now=301)

    assert "idle" not in server.list_agents()


@pytest.mark.asyncio
async def test_stop_cancels_active_and_queued_mailbox_futures() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingAgent(Agent):
        async def handle_invoke(self, payload):
            started.set()
            await release.wait()
            return payload

    agent = BlockingAgent("child", storage=MemoryStorage())
    await agent.start()
    active = asyncio.get_running_loop().create_future()
    queued = asyncio.get_running_loop().create_future()
    agent.enqueue("invoke", {"call": 1}, future=active)
    agent.enqueue("invoke", {"call": 2}, future=queued)
    await started.wait()

    await asyncio.wait_for(agent.stop(), timeout=0.5)

    assert active.cancelled()
    assert queued.cancelled()
    assert agent.is_busy is False


@pytest.mark.asyncio
async def test_explicit_eviction_cancels_active_invocation_and_completes() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingAgent(Agent):
        async def handle_invoke(self, payload):
            started.set()
            await release.wait()
            return payload

    server = AgentServer(BlockingAgent)
    agent = server.get_or_create("child")
    await agent.start()
    result = asyncio.get_running_loop().create_future()
    agent.enqueue("invoke", {}, future=result)
    await started.wait()

    await asyncio.wait_for(server.evict("child"), timeout=0.5)

    assert result.cancelled()
    assert "child" not in server.list_agents()


@pytest.mark.asyncio
async def test_action_cancellation_does_not_stop_mailbox_processor() -> None:
    class CancellableAgent(Agent):
        async def handle_invoke(self, payload):
            if payload.get("cancel"):
                raise asyncio.CancelledError
            return payload

    agent = CancellableAgent("child", storage=MemoryStorage())
    await agent.start()
    cancelled = asyncio.get_running_loop().create_future()
    agent.enqueue("invoke", {"cancel": True}, future=cancelled)
    with pytest.raises(asyncio.CancelledError):
        await cancelled

    succeeded = asyncio.get_running_loop().create_future()
    agent.enqueue("invoke", {"value": 2}, future=succeeded)
    assert await succeeded == {"value": 2}
    await agent.stop()
