"""Transport-agnostic Agent with event emission and optional persistence."""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
from copy import deepcopy
import inspect
import json
import logging
from dataclasses import dataclass, field
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Generic,
    TYPE_CHECKING,
    TypeVar,
    Union,
    Set,
    List,
    Dict,
    Type,
)

from ai_query.agents.hooks import (
    AgentHooks,
    AfterStepContext,
    AfterToolCallContext,
    BeforeStepContext,
    BeforeToolCallContext,
    merge_hooks,
)
from ai_query.agents.storage import EventLogStorage, MemoryStorage, Storage
from ai_query.agents.websocket import Connection, ConnectionContext
from ai_query.model import LanguageModel
from ai_query.types import (
    AbortController,
    AbortError,
    AbortSignal,
    AfterToolCallResult,
    AfterToolCallEvent,
    BeforeToolCallResult,
    Message,
    BeforeToolCallEvent,
    OnAfterToolCall,
    OnBeforeToolCall,
    OnStepFinish,
    OnStepStart,
    ReasoningEvent,
    StepResult,
    StepControl,
    StepFinishEvent,
    StepStartEvent,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)

if TYPE_CHECKING:
    from ai_query.agents.events import EventBus
    from ai_query.agents.session import AgentSession
    from ai_query.agents.transport import AgentTransport
    from ai_query.agents.transport.base import _AgentCallEventObserver
    from ai_query.agents.turn import AgentTurn, TurnOptions
    from ai_query.types import (
        OnReasoningEvent,
        ProviderOptions,
        ReasoningConfig,
        RetryPolicy,
        StopCondition,
        ToolSet,
    )
    from pydantic import BaseModel


Content = Union[str, List[Any]]

# Type alias for emit handler callback
EmitHandler = Callable[[str, Dict[str, Any], int], Awaitable[None]]

logger = logging.getLogger(__name__)

# Generic TypeVar for the Agent's state. Defaults to Dict[str, Any].
StateT = TypeVar("StateT", bound=Union[Dict[str, Any], "BaseModel"])

# Generic TypeVar for type-safe agent proxies. T can be any subclass of Agent.
T = TypeVar("T", bound="Agent")


@dataclass
class Context:
    """Context for the current operation being processed by the agent."""

    connection: Union[Connection, None] = None
    ctx: Union[ConnectionContext, None] = None
    signal: Union[AbortSignal, None] = None


def action(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator to mark an agent method as an externally callable action."""
    setattr(func, "__is_action__", True)
    return func


@dataclass
class _Envelope:
    kind: str
    payload: Any
    connection: Union[Connection, None] = None
    ctx: Union[ConnectionContext, None] = None
    future: Union[asyncio.Future, None] = None
    signal: Union[AbortSignal, None] = None
    call_observer: Union["_AgentCallEventObserver", None] = None


@dataclass
class Event:
    """An emitted event with ID for replay support."""

    id: int
    type: str
    data: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "type": self.type, "data": self.data}


AgentEventHandler = Callable[[Event], Awaitable[None]]


class AgentCallProxy(Generic[T]):
    """A type-safe proxy for making fluent calls to another agent.

    This class enables static analysis and autocompletion for remote agent calls.
    """

    def __init__(
        self,
        transport: "AgentTransport",
        target_id: str,
        *,
        timeout: Union[float, None] = 30.0,
        signal: Union[AbortSignal, None] = None,
        on_event: Union[AgentEventHandler, None] = None,
    ):
        self._transport = transport
        self._target_id = target_id
        self._timeout = timeout
        self._signal = signal
        self._on_event = on_event

    def __getattr__(self, name: str) -> Callable[..., Awaitable[Any]]:
        """Captures the method name and returns an awaitable RPC function."""

        async def method_proxy(**kwargs: Any) -> Any:
            """The inner function that is awaited to perform the RPC call."""
            # The payload format is compatible with the agent's handle_invoke method
            payload = {"method": name, "params": kwargs}
            if self._on_event is None:
                result = await self._transport.invoke(
                    self._target_id,
                    payload,
                    timeout=self._timeout,
                    signal=self._signal,
                )
            else:
                if not getattr(self._transport, "supports_call_events", False):
                    raise NotImplementedError(
                        f"{type(self._transport).__name__} does not support "
                        "observing invoke events"
                    )
                result = await self._transport.invoke(
                    self._target_id,
                    payload,
                    timeout=self._timeout,
                    signal=self._signal,
                    on_event=self._on_event,
                )

            if "error" in result:
                raise RuntimeError(f"Agent call failed: {result['error']}")

            return result.get("result")

        return method_proxy


class Agent(Generic[StateT]):
    """A transport-agnostic AI agent with event emission and optional persistence.

    The Agent emits events during its work. How those events are delivered to
    clients is determined by the transport layer (serve(), AgentServer, etc.).

    Example:
        class ResearchBot(Agent):
            state = {"status": "idle", "results": []} # Blueprint

            async def research(self, query: str):
                await self.update_state(status="searching")
                results = await self.search(query)
                await self.update_state(status="done", results=results)
    """

    # Class-level flag to enable event persistence for replay
    enable_event_log: bool = False

    # Optional retention bound for replayable events. ``None`` preserves the
    # complete history. Services should set a finite value based on their
    # reconnect window so durable logs cannot grow without bound.
    event_log_limit: int | None = None

    # Internal blueprint for state (don't set this directly, use 'state = ...')
    _state_blueprint: Any = None
    state_model: Any = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # Magic: Sniff the 'state' attribute in the class body
        if "state" in cls.__dict__:
            blueprint = cls.__dict__["state"]
            # Check if it's a Pydantic model class
            if isinstance(blueprint, type) and (
                hasattr(blueprint, "model_validate") or hasattr(blueprint, "validate")
            ):
                cls.state_model = blueprint
                cls._state_blueprint = None
            else:
                # Treat as a dictionary/initial value blueprint
                cls._state_blueprint = blueprint
                cls.state_model = None

            # Remove it from class dict so the 'state' @property works
            # (Otherwise it shadows the property)
            try:
                delattr(cls, "state")
            except (AttributeError, KeyError):
                pass

    def __init__(
        self,
        id: str,
        *,
        model: Union[LanguageModel, None] = None,
        system: str = "You are a helpful assistant.",
        tools: Union[ToolSet, None] = None,
        storage: Union[Storage, None] = None,
        initial_state: Union[StateT, None] = None,
        stop_when: Union[StopCondition, List[StopCondition], None] = None,
        provider_options: Union[ProviderOptions, None] = None,
        reasoning: Union[ReasoningConfig, None] = None,
        retry: RetryPolicy | None = None,
        on_reasoning_event: Union[OnReasoningEvent, None] = None,
        hooks: AgentHooks | None = None,
        transport: Union[AgentTransport, None] = None,
        event_bus: Union[EventBus, None] = None,
    ) -> None:
        self._id = id
        self._storage = storage or MemoryStorage()

        # Combine class-level blueprint with instance-level initial_state
        if initial_state is not None:
            self._initial_state = initial_state
        else:
            # Fallback to blueprint if it's a dict
            self._initial_state = (
                self._state_blueprint if self._state_blueprint is not None else {}
            )

        self.model = model
        self.system = system
        self.tools = tools or {}
        self.stop_when = stop_when
        self.provider_options = provider_options
        self.reasoning = reasoning
        self.retry = retry
        self._on_reasoning_event_callback = on_reasoning_event
        self.hooks = hooks

        # Agent state
        self._state: Union[StateT, None] = None
        self._messages: List[Message] = []
        self._session: AgentSession | None = None
        self._active_turn: AgentTurn | None = None

        # Event log for durability & replay
        self._event_log: List[Dict[str, Any]] = []
        self._event_counter: int = 0
        # Serializes event persistence/delivery with SSE replay registration so
        # a live event cannot overtake an older replayed event on the wire.
        self._event_delivery_lock = asyncio.Lock()

        # Communication
        self._transport = transport
        self._event_bus = event_bus

        # Emit handler - injected by transport layer (serve, AgentServer, etc.)
        # Signature: async def handler(event_type: str, data: dict, event_id: int)
        self._emit_handler: Union[EmitHandler, None] = None

        # Connection tracking (used by serve() internally)
        self._connections: Set[Connection] = set()
        self._sse_connections: Set[Any] = set()

        # Actor mailbox for serialized message processing
        self._mailbox: asyncio.Queue[_Envelope] = asyncio.Queue()
        self._processor_task: Union[asyncio.Task, None] = None
        self._active_envelope: Union[_Envelope, None] = None
        self._running = False
        self._start_lock = asyncio.Lock()

        # Invocation state is task-local so detached work cannot read the
        # context or observer belonging to a later mailbox operation.
        self._context_var: ContextVar[Context] = ContextVar(
            f"agent_context_{self._id}",
            default=Context(),
        )
        self._call_observer_var: ContextVar[
            Union["_AgentCallEventObserver", None]
        ] = ContextVar(
            f"agent_call_observer_{self._id}",
            default=None,
        )

        # Action registry
        self._action_map: Dict[str, Callable[..., Awaitable[Any]]] = {}

    # ─── Properties ────────────────────────────────────────────────────────

    @property
    def id(self) -> str:
        return self._id

    @property
    def storage(self) -> Storage:
        return self._storage

    @property
    def state(self) -> StateT:
        if self._state is None:
            raise RuntimeError(
                "Agent not started. Call 'await agent.start()' or use "
                "'async with agent:' context manager."
            )
        return self._state

    @property
    def messages(self) -> List[Message]:
        return self._messages

    @property
    def session(self) -> AgentSession:
        """The persistent conversation and its active turn."""
        if self._session is None:
            from ai_query.agents.session import AgentSession

            self._session = AgentSession(self)
        return self._session

    @property
    def context(self) -> Context:
        """Context for the current task's mailbox invocation."""
        return self._context_var.get()

    @property
    def is_busy(self) -> bool:
        """Whether this agent owns an active or queued mailbox operation."""
        return (
            self._active_envelope is not None
            or not self._mailbox.empty()
            or self.session.active_turn is not None
        )

    # ─── Event Emission (The Core API) ─────────────────────────────────────

    async def emit(
        self,
        event: str,
        data: Dict[str, Any],
        *,
        replay: bool = True,
    ) -> int:
        """Emit an event. Returns the event ID."""
        call_observer = self._call_observer_var.get()
        if call_observer is not None:
            # A handler that re-enters this agent would otherwise wait forever
            # on the delivery lock already held by its outer emit().
            call_observer.raise_if_reentrant()

        async with self._event_delivery_lock:
            # Assign ID
            self._event_counter += 1
            event_id = self._event_counter

            if replay:
                # Log replayable event only
                event_record = {
                    "id": event_id,
                    "type": event,
                    "data": deepcopy(data),
                }
                self._event_log.append(event_record)
                self._prune_event_log()

            # Persist if enabled and replayable
            if replay and self.enable_event_log:
                await self._persist_event(event_record)
            elif self.enable_event_log:
                await self._persist_event_counter(event_id)

            # Deliver via handler (set by transport layer)
            if self._emit_handler:
                delivered_data = event_record["data"] if replay else data
                await self._emit_handler(event, delivered_data, event_id)

            if call_observer is not None:
                observed_data = deepcopy(event_record["data"] if replay else data)
                try:
                    await call_observer.notify(
                        Event(id=event_id, type=event, data=observed_data)
                    )
                except asyncio.CancelledError:
                    task = asyncio.current_task()
                    if task is not None and task.cancelling():
                        raise
                    logger.exception(
                        "Agent call event handler was cancelled for %s", self.id
                    )
                except Exception:
                    logger.exception("Agent call event handler failed for %s", self.id)

            return event_id

    async def replay_events(self, after_id: int = 0) -> AsyncIterator[Event]:
        """Yield events after the given ID for replay."""
        # Freeze the replay boundary. Events appended after this snapshot are
        # delivered live, rather than unexpectedly extending this iterator.
        for event_record in list(self._event_log):
            if event_record["id"] > after_id:
                yield Event(
                    id=event_record["id"],
                    type=event_record["type"],
                    data=event_record["data"],
                )

    async def clear_event_log(self) -> None:
        """Clear the event log."""
        self._event_log = []
        self._event_counter = 0
        if self.enable_event_log:
            storage = self._event_log_storage()
            if storage is not None:
                await storage.delete_events(f"{self._id}:event_log")
            else:
                await self._storage.delete(f"{self._id}:event_log")
        from ai_query.agents.session import _SessionRepository

        await _SessionRepository(self._storage, self._id).touch(
            message_count=len(self._messages),
            event_count=0,
        )

    def _event_log_storage(self) -> EventLogStorage | None:
        if isinstance(self._storage, EventLogStorage):
            return self._storage
        return None

    async def _persist_event(self, event: dict[str, Any]) -> None:
        storage = self._event_log_storage()
        if storage is not None:
            await storage.append_event(
                f"{self._id}:event_log",
                event,
                limit=self.event_log_limit,
            )
            return
        await self._storage.set(f"{self._id}:event_log", self._event_log)

    async def _persist_event_counter(self, event_id: int) -> None:
        storage = self._event_log_storage()
        if storage is not None:
            await storage.set_event_counter(f"{self._id}:event_log", event_id)

    def _prune_event_log(self) -> None:
        limit = self.event_log_limit
        if limit is None:
            return
        if limit <= 0:
            self._event_log.clear()
            return
        overflow = len(self._event_log) - limit
        if overflow > 0:
            del self._event_log[:overflow]

    # ─── State Management ──────────────────────────────────────────────────

    async def set_state(self, state: StateT) -> None:
        """Set the agent's state and persist to storage."""
        self._state = state
        await self.save_state()
        # Emit state change event
        payload = self._get_state_dict()
        await self.emit("state", {"state": payload})

    async def update_state(self, **kwargs: Any) -> None:
        """Merge updates into the agent's state."""
        if hasattr(self.state, "model_copy"):
            # Pydantic v2
            new_state = self.state.model_copy(update=kwargs)  # type: ignore
        elif hasattr(self.state, "copy"):
            # Dict or Pydantic v1
            if isinstance(self.state, dict):
                new_state = {**self.state, **kwargs}  # type: ignore
            else:
                # Pydantic v1
                new_state = self.state.copy(update=kwargs)  # type: ignore
        else:
            raise TypeError(f"Unsupported state type: {type(self.state)}")

        await self.set_state(new_state)  # type: ignore

    async def save_state(self) -> None:
        """Persist the current state to storage."""
        payload = self._get_state_dict()
        await self._storage.set(f"{self._id}:state", payload)
        from ai_query.agents.session import _SessionRepository

        await _SessionRepository(self._storage, self._id).touch(
            message_count=len(self._messages),
            event_count=len(self._event_log),
        )

    def _get_state_dict(self) -> Dict[str, Any]:
        """Convert state to a dictionary for storage or transit."""
        if self._state is None:
            return {}
        if hasattr(self._state, "model_dump"):
            return self._state.model_dump()  # type: ignore
        if hasattr(self._state, "dict"):
            return self._state.dict()  # type: ignore
        return self._state  # type: ignore

    async def clear(self) -> None:
        """Clear message history."""
        self._messages = []
        await self._persist_messages()

    async def _persist_messages(self) -> None:
        await self._storage.set(
            f"{self._id}:messages", [message.to_dict() for message in self._messages]
        )
        from ai_query.agents.session import _SessionRepository

        await _SessionRepository(self._storage, self._id).touch(
            message_count=len(self._messages),
            event_count=len(self._event_log),
        )

    def _append_step_message(self, step: StepResult) -> None:
        if step.tool_calls:
            assistant_content: list[Any] = []
            assistant_content.extend(step.reasoning_parts)
            if step.text:
                assistant_content.append(TextPart(text=step.text))
            for tool_call in step.tool_calls:
                assistant_content.append(ToolCallPart(tool_call=tool_call))

            self._messages.append(
                Message(
                    role="assistant",
                    content=assistant_content if assistant_content else "",
                )
            )

            tool_result_parts = [
                ToolResultPart(tool_result=tool_result)
                for tool_result in step.tool_results
            ]
            if tool_result_parts:
                self._messages.append(Message(role="tool", content=tool_result_parts))
            return

        if step.reasoning_parts:
            assistant_content = [*step.reasoning_parts]
            if step.text:
                assistant_content.append(TextPart(text=step.text))
            self._messages.append(Message(role="assistant", content=assistant_content))
            return

        if step.text:
            self._messages.append(Message(role="assistant", content=step.text))

    def _append_step_messages(
        self, steps: list[StepResult] | None, fallback_response: str
    ) -> None:
        if not steps:
            self._messages.append(Message(role="assistant", content=fallback_response))
            return

        for step in steps:
            self._append_step_message(step)

    async def _get_result_steps(self, result: Any) -> list[StepResult] | None:
        steps_property = getattr(type(result), "steps", None)
        if not isinstance(steps_property, property):
            return None

        return await result.steps

    async def _handle_reasoning_event(self, event: "ReasoningEvent") -> None:
        if self._on_reasoning_event_callback:
            callback_result = self._on_reasoning_event_callback(event)
            if inspect.isawaitable(callback_result):
                await callback_result

        await self.emit(
            "reasoning",
            {
                "kind": event.kind,
                "provider": event.provider,
                "text": event.text,
                "data": event.data,
            },
        )

    def _resolve_hooks(self, override: AgentHooks | None = None) -> AgentHooks:
        return merge_hooks(self.hooks, override)

    @staticmethod
    def _merge_step_control(*results: StepControl | None) -> StepControl | None:
        merged = StepControl()
        seen = False
        for result in results:
            if result is None:
                continue
            seen = True
            merged.inject_messages.extend(result.inject_messages)
            merged.stop = merged.stop or result.stop
            if result.stop_reason is not None:
                merged.stop_reason = result.stop_reason
        return merged if seen else None

    @staticmethod
    def _merge_before_tool_call_results(
        *results: BeforeToolCallResult | None,
    ) -> BeforeToolCallResult | None:
        blocked = False
        reason: str | None = None
        seen = False
        for result in results:
            if result is None:
                continue
            seen = True
            blocked = blocked or result.block
            if result.reason is not None:
                reason = result.reason
        if not seen:
            return None
        return BeforeToolCallResult(block=blocked, reason=reason)

    @staticmethod
    def _merge_after_tool_call_results(
        *results: AfterToolCallResult | None,
    ) -> AfterToolCallResult | None:
        merged = AfterToolCallResult()
        seen = False
        for result in results:
            if result is None:
                continue
            seen = True
            if result.result is not None:
                merged.result = result.result
            if result.is_error is not None:
                merged.is_error = result.is_error
            if result.terminate is not None:
                merged.terminate = result.terminate
            if result.terminate_reason is not None:
                merged.terminate_reason = result.terminate_reason
        return merged if seen else None

    async def before_step(self, ctx: BeforeStepContext) -> StepControl | None:
        return None

    async def after_step(self, ctx: AfterStepContext) -> None:
        return None

    async def before_tool_call(
        self, ctx: BeforeToolCallContext
    ) -> BeforeToolCallResult | None:
        return None

    async def after_tool_call(
        self, ctx: AfterToolCallContext
    ) -> AfterToolCallResult | None:
        return None

    async def on_reasoning_event(self, event: ReasoningEvent) -> None:
        return None

    def _build_runtime_callbacks(
        self,
        *,
        turn: "AgentTurn | None" = None,
        hooks: AgentHooks | None = None,
        signal: AbortSignal | None = None,
    ) -> tuple[
        OnStepStart,
        OnStepFinish,
        OnBeforeToolCall,
        OnAfterToolCall,
        Callable[[ReasoningEvent], Awaitable[None]],
    ]:
        active_hooks = self._resolve_hooks(hooks)
        runtime_signal = signal or AbortController().signal

        async def before_step(event: StepStartEvent):
            ctx = BeforeStepContext(
                agent=self,
                turn=turn,
                step_number=event.step_number,
                event=event,
                signal=runtime_signal,
            )
            method_result = self.before_step(ctx)
            if inspect.isawaitable(method_result):
                method_result = await method_result
            hook_result = None
            if active_hooks.before_step:
                hook_result = active_hooks.before_step(ctx)
                if inspect.isawaitable(hook_result):
                    hook_result = await hook_result
            return self._merge_step_control(method_result, hook_result)

        async def after_step(event: StepFinishEvent) -> None:
            ctx = AfterStepContext(
                agent=self,
                turn=turn,
                step_number=event.step_number,
                event=event,
                signal=runtime_signal,
            )
            method_result = self.after_step(ctx)
            if inspect.isawaitable(method_result):
                await method_result
            if active_hooks.after_step:
                callback_result = active_hooks.after_step(ctx)
                if inspect.isawaitable(callback_result):
                    await callback_result

        async def before_tool_call(event: BeforeToolCallEvent):
            ctx = BeforeToolCallContext(
                agent=self,
                turn=turn,
                step_number=event.step_number,
                event=event,
                signal=runtime_signal,
            )
            method_result = self.before_tool_call(ctx)
            if inspect.isawaitable(method_result):
                method_result = await method_result
            hook_result = None
            if active_hooks.before_tool_call:
                hook_result = active_hooks.before_tool_call(ctx)
                if inspect.isawaitable(hook_result):
                    hook_result = await hook_result
            return self._merge_before_tool_call_results(method_result, hook_result)

        async def after_tool_call(event: AfterToolCallEvent):
            ctx = AfterToolCallContext(
                agent=self,
                turn=turn,
                step_number=event.step_number,
                event=event,
                signal=runtime_signal,
            )
            method_result = self.after_tool_call(ctx)
            if inspect.isawaitable(method_result):
                method_result = await method_result
            hook_result = None
            if active_hooks.after_tool_call:
                hook_result = active_hooks.after_tool_call(ctx)
                if inspect.isawaitable(hook_result):
                    hook_result = await hook_result
            return self._merge_after_tool_call_results(method_result, hook_result)

        async def reasoning_handler(event: ReasoningEvent) -> None:
            method_result = self.on_reasoning_event(event)
            if inspect.isawaitable(method_result):
                await method_result
            if active_hooks.on_reasoning_event:
                callback_result = active_hooks.on_reasoning_event(event)
                if inspect.isawaitable(callback_result):
                    await callback_result
            await self._handle_reasoning_event(event)

        return before_step, after_step, before_tool_call, after_tool_call, reasoning_handler

    # ─── Chat & Streaming ──────────────────────────────────────────────────

    async def chat(
        self,
        message: Content,
        *,
        signal: Union[AbortSignal, None] = None,
    ) -> str:
        """Send a message and get a response."""
        if signal:
            signal.throw_if_aborted()

        if self.model is None:
            raise ValueError(
                "No model provided for Agent. Please pass a model to the Agent constructor "
                "or set agent.model before calling chat()."
            )

        msg_content = message if isinstance(message, str) else message
        self._messages.append(Message(role="user", content=msg_content))

        try:
            return await self._do_chat(signal=signal)
        except AbortError:
            if self._messages and self._messages[-1].role == "user":
                self._messages.pop()
            raise

    async def _do_chat(self, *, signal: AbortSignal | None = None) -> str:
        from ai_query import stream_text

        # Ensure model is set (should have been checked by caller)
        if self.model is None:
            raise ValueError("Agent model is not configured")

        (
            before_step,
            after_step,
            before_tool_call,
            after_tool_call,
            reasoning_handler,
        ) = self._build_runtime_callbacks(signal=signal)

        result = stream_text(
            model=self.model,
            system=self.system,
            messages=self._messages,
            tools=self.tools if self.tools else None,
            stop_when=self.stop_when,
            on_step_start=before_step,
            on_step_finish=after_step,
            before_tool_call=before_tool_call,
            after_tool_call=after_tool_call,
            provider_options=self.provider_options,
            reasoning=self.reasoning,
            retry=self.retry,
            signal=signal,
            on_reasoning_event=reasoning_handler,
        )

        full_response = ""
        async for chunk in result.text_stream:
            full_response += chunk

        self._append_step_messages(await self._get_result_steps(result), full_response)
        await self._persist_messages()
        return full_response

    def turn(
        self,
        message: Content,
        *,
        options: Any = None,
    ) -> Any:
        """Create a live turn for advanced eventful execution."""
        return self.session.turn(message, options=options)

    def _finish_turn(self, turn: AgentTurn) -> None:
        if self._active_turn is turn:
            self._active_turn = None

    async def run(
        self,
        message: Content,
        *,
        options: Any = None,
    ) -> Any:
        """Run a turn and return its structured result."""
        turn = self.turn(message, options=options)
        return await turn.result()

    async def stream(
        self,
        message: Content,
        *,
        signal: Union[AbortSignal, None] = None,
    ) -> AsyncIterator[str]:
        """Stream a response chunk by chunk."""
        if signal:
            signal.throw_if_aborted()

        if self.model is None:
            raise ValueError(
                "No model provided for Agent. Please pass a model to the Agent constructor "
                "or set agent.model before calling chat()."
            )

        # Ensure model is set for type checker
        assert self.model is not None

        (
            before_step,
            after_step,
            before_tool_call,
            after_tool_call,
            reasoning_handler,
        ) = self._build_runtime_callbacks(signal=signal)

        msg_content = message if isinstance(message, str) else message
        self._messages.append(Message(role="user", content=msg_content))

        from ai_query import stream_text

        result = stream_text(
            model=self.model,
            system=self.system,
            messages=self._messages,
            tools=self.tools if self.tools else None,
            stop_when=self.stop_when,
            on_step_start=before_step,
            on_step_finish=after_step,
            before_tool_call=before_tool_call,
            after_tool_call=after_tool_call,
            provider_options=self.provider_options,
            reasoning=self.reasoning,
            retry=self.retry,
            signal=signal,
            on_reasoning_event=reasoning_handler,
        )

        full_response = ""
        async for chunk in result.text_stream:
            if signal and signal.aborted:
                self._messages.pop()
                raise AbortError(signal.reason)
            full_response += chunk
            yield chunk

        self._append_step_messages(await self._get_result_steps(result), full_response)
        await self._persist_messages()

    # ─── Lifecycle ─────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start the agent, loading state from storage.

        This method is idempotent and concurrency-safe.
        """
        # Hot State Optimization: Check if already started
        if self._state is not None:
            return

        async with self._start_lock:
            # Double-check inside lock
            if self._state is not None:
                return

            # Load state
            state_data = await self._storage.get(f"{self._id}:state")

            if state_data is not None:
                if self.state_model:
                    # Use Pydantic to parse
                    if hasattr(self.state_model, "model_validate"):
                        self._state = self.state_model.model_validate(state_data)  # type: ignore
                    else:
                        self._state = self.state_model(**state_data)  # type: ignore
                else:
                    self._state = state_data  # type: ignore
            else:
                # Use initial state
                initial = self._initial_state if self._initial_state is not None else {}
                if self.state_model and isinstance(initial, dict):
                    if hasattr(self.state_model, "model_validate"):
                        self._state = self.state_model.model_validate(initial)  # type: ignore
                    else:
                        self._state = self.state_model(**initial)  # type: ignore
                else:
                    self._state = initial  # type: ignore

            # Load messages
            messages_data = await self._storage.get(f"{self._id}:messages")
            if messages_data:
                self._messages = [Message.from_dict(message) for message in messages_data]

            # Load event log if persistence is enabled
            if self.enable_event_log:
                storage = self._event_log_storage()
                if storage is not None:
                    self._event_log, self._event_counter = await storage.load_events(
                        f"{self._id}:event_log",
                        limit=self.event_log_limit,
                    )
                else:
                    event_log_data = await self._storage.get(f"{self._id}:event_log")
                    if event_log_data:
                        self._event_log = event_log_data
                        self._prune_event_log()
                        self._event_counter = max(
                            (e.get("id", 0) for e in event_log_data), default=0
                        )

            # Build action map
            for name in dir(self):
                attr = getattr(self, name)
                if hasattr(attr, "__is_action__"):
                    self._action_map[name] = attr

            self._running = True
            self._processor_task = asyncio.create_task(self._process_mailbox())
            await self.on_start()

    async def stop(self) -> None:
        """Stop the agent."""
        active_turn = self.session.active_turn
        if active_turn is not None:
            active_turn.abort("Agent stopped")
            task = active_turn._task
            if task is not None and task is not asyncio.current_task():
                await asyncio.gather(task, return_exceptions=True)
            self._finish_turn(active_turn)
        self._running = False
        if self._processor_task is not None:
            self._processor_task.cancel()
            try:
                await self._processor_task
            except asyncio.CancelledError:
                pass
            self._processor_task = None
        self._cancel_queued_envelopes()
        await self.on_stop()

    async def on_start(self) -> None:
        """Override to run logic when agent starts."""
        pass

    async def on_stop(self) -> None:
        """Override to run logic when agent stops."""
        pass

    async def __aenter__(self) -> "Agent":
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.stop()

    # ─── Connection Handling (used by serve/transport) ─────────────────────

    async def on_connect(self, connection: Connection, ctx: ConnectionContext) -> None:
        """Called when a client connects. Override for custom logic."""
        self._connections.add(connection)

    async def on_message(
        self, connection: Connection, message: Union[str, bytes]
    ) -> None:
        """Called when a message is received. Override to handle messages."""
        pass

    async def on_close(self, connection: Connection, code: int, reason: str) -> None:
        """Called when a client disconnects. Override for cleanup."""
        self._connections.discard(connection)

    # ─── Actor Mailbox ─────────────────────────────────────────────────────

    async def _process_mailbox(self) -> None:
        """Process enqueued messages serially (actor pattern)."""
        while self._running:
            try:
                envelope = await self._mailbox.get()
            except asyncio.CancelledError:
                break

            self._active_envelope = envelope
            try:
                result = await self._handle_envelope(envelope)
                if envelope.future is not None and not envelope.future.done():
                    envelope.future.set_result(result)
            except asyncio.CancelledError:
                self._cancel_envelope(envelope)
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise
            except Exception as e:
                if envelope.future is not None and not envelope.future.done():
                    envelope.future.set_exception(e)
            finally:
                self._active_envelope = None
                self._mailbox.task_done()

    @staticmethod
    def _cancel_envelope(envelope: _Envelope) -> None:
        if envelope.call_observer is not None:
            envelope.call_observer.close()
        if envelope.future is not None and not envelope.future.done():
            envelope.future.cancel()

    def _cancel_queued_envelopes(self) -> None:
        while True:
            try:
                envelope = self._mailbox.get_nowait()
            except asyncio.QueueEmpty:
                return
            self._cancel_envelope(envelope)
            self._mailbox.task_done()

    async def _handle_envelope(self, envelope: _Envelope) -> Any:
        context_token = self._context_var.set(
            Context(
                connection=envelope.connection,
                ctx=envelope.ctx,
                signal=envelope.signal,
            )
        )
        observer_token = self._call_observer_var.set(envelope.call_observer)

        try:
            if envelope.kind == "connect":
                assert envelope.connection is not None
                assert envelope.ctx is not None
                await self.on_connect(envelope.connection, envelope.ctx)
            elif envelope.kind == "message":
                assert envelope.connection is not None
                await self.on_message(envelope.connection, envelope.payload)
            elif envelope.kind == "close":
                assert envelope.connection is not None
                code, reason = envelope.payload
                await self.on_close(envelope.connection, code, reason)
            elif envelope.kind == "action":
                name = envelope.payload["name"]
                params = envelope.payload["params"]
                if name not in self._action_map:
                    raise ValueError(f"Action '{name}' not found on agent {self.id}")

                res = self._action_map[name](**params)
                if asyncio.iscoroutine(res):
                    return await res
                return res
            elif envelope.kind == "invoke":
                return await self.handle_invoke(envelope.payload)
            return None
        finally:
            # The target owns the action completion boundary. Close before
            # _process_mailbox resolves the caller's future so tasks detached
            # by this invocation cannot race caller-side cleanup and emit one
            # last observed event after the action has returned.
            if envelope.call_observer is not None:
                envelope.call_observer.close()
            self._call_observer_var.reset(observer_token)
            self._context_var.reset(context_token)

    def enqueue(
        self,
        kind: str,
        payload: Any = None,
        connection: Union[Connection, None] = None,
        ctx: Union[ConnectionContext, None] = None,
        future: Union[asyncio.Future, None] = None,
        signal: Union[AbortSignal, None] = None,
        call_observer: Union["_AgentCallEventObserver", None] = None,
    ) -> None:
        """Enqueue a message for serial processing."""
        self._mailbox.put_nowait(
            _Envelope(
                kind=kind,
                payload=payload,
                connection=connection,
                ctx=ctx,
                future=future,
                signal=signal,
                call_observer=call_observer,
            )
        )

    # ─── Server ────────────────────────────────────────────────────────────

    def serve(
        self,
        host: str = "localhost",
        port: int = 8080,
    ) -> None:
        """Start a server with WebSocket, SSE, and REST endpoints."""
        from ai_query.agents.server import AgentServer

        server = AgentServer(self.__class__)
        server.serve(host=host, port=port)

    # ─── Serverless Request Handling ───────────────────────────────────────

    async def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Handle a serverless request."""
        if self._state is None:
            await self.start()

        action = request.get("action", "chat")

        if action == "chat":
            message = request.get("message", "")
            response = await self.chat(message)
            return {"agent_id": self.id, "response": response}

        elif action == "action":
            name = request.get("name")
            params = request.get("params", {})
            if not name:
                return {"error": "Missing 'name' in action request"}

            # Enqueue to ensure sequential execution
            future = asyncio.get_running_loop().create_future()
            self.enqueue("action", {"name": name, "params": params}, future=future)
            result = await future
            return {"agent_id": self.id, "result": result}

        elif action == "invoke":
            payload = request.get("payload", {})
            # Try to handle as action if it has 'method'
            if "method" in payload:
                method = payload["method"]
                params = payload.get("params", {})
                if method in self._action_map:
                    future = asyncio.get_running_loop().create_future()
                    self.enqueue(
                        "action", {"name": method, "params": params}, future=future
                    )
                    result = await future
                    return {"agent_id": self.id, "result": result}

            result = await self.handle_invoke(payload)
            return {"agent_id": self.id, "result": result}

        elif action == "state":
            return {"agent_id": self.id, "state": self._get_state_dict()}

        return {"error": f"Unknown action: {action}"}

    def call(
        self,
        agent_id: str,
        *,
        agent_cls: type[T],
        timeout: Union[float, None] = 30.0,
        signal: Union[AbortSignal, None] = None,
        on_event: Union[AgentEventHandler, None] = None,
    ) -> AgentCallProxy[T]:
        """Returns a type-safe proxy for making fluent calls to another agent."""
        if self._transport is None:
            raise RuntimeError(
                "No transport configured. Agents must be managed by an AgentServer "
                "or provided a transport manually to use call()."
            )
        return AgentCallProxy(
            self._transport,
            agent_id,
            timeout=timeout,
            signal=signal,
            on_event=on_event,
        )

    async def handle_invoke(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Handle an incoming call from another agent."""
        method = payload.get("method")
        params = payload.get("params", {})

        if not method:
            return {"error": "Missing 'method' in call payload"}

        # 1. Check if it's a registered action
        if method in self._action_map:
            try:
                res = self._action_map[method](**params)
                result = await res if asyncio.iscoroutine(res) else res
                return {"result": result}
            except Exception as e:
                return {"error": str(e)}

        # 2. Legacy support: look for on_call_ method on self
        handler = getattr(self, f"on_call_{method}", None)
        if handler and callable(handler):
            try:
                res = handler(**params)
                if asyncio.iscoroutine(res):
                    result = await res
                else:
                    result = res
                return {"result": result}
            except Exception as e:
                return {"error": str(e)}

        return {"error": f"Method '{method}' not implemented on agent {self.id}"}

    async def handle_request_stream(
        self, request: Dict[str, Any]
    ) -> AsyncIterator[str]:
        """Serverless streaming request handler.

        ``stream="events"`` emits the public ``AgentTurn`` event vocabulary.
        Other values preserve the legacy text ``start/chunk/end`` protocol.
        """
        # Ensure agent is started
        if self._state is None:
            await self.start()

        action = request.get("action", "chat")

        if action == "chat":
            message = request.get("message", "")

            if request.get("stream") == "events":
                from ai_query.agents.turn_codec import turn_event_to_sse

                turn = self.turn(message)
                try:
                    async for event in turn.events():
                        yield turn_event_to_sse(event)

                    # Retrieve a failed task after its typed turn.failed event was sent.
                    try:
                        await turn.result()
                    except Exception:
                        pass
                finally:
                    if not turn.done:
                        turn.abort("Turn event stream disconnected")
                        if turn._task is not None:
                            turn._task.add_done_callback(
                                lambda task: None
                                if task.cancelled()
                                else task.exception()
                            )
                return

            try:
                # Start event
                yield "event: start\ndata: \n\n"

                full_text = ""
                # Stream chunks using the agent's stream method
                async for chunk in self.stream(message):
                    full_text += chunk
                    # SSE format: JSON-encode the chunk for proper parsing by client
                    yield f"event: chunk\ndata: {json.dumps(chunk)}\n\n"

                # End event with full text
                yield f"event: end\ndata: {json.dumps(full_text)}\n\n"

            except Exception as e:
                yield f"event: error\ndata: {json.dumps(str(e))}\n\n"
        else:
            yield f"event: error\ndata: {json.dumps(f'Streaming not supported for action: {action}')}\n\n"
