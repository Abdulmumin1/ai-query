# Changelog
Note: version releases in the 0.x.y range may introduce breaking changes.

## 1.13.0

- minor: Add first-class hydrated agent sessions, stable turn steering controls, and persisted server session catalogs
- patch: Preserve image content parts in agent server response payloads

## 1.12.2

- patch: Prevent idle eviction from cancelling active HTTP and mailbox operations, and settle pending callers when an agent stops.

## 1.12.1

- patch: Keep cache-affinity request fields adapter-owned instead of sending OpenAI's prompt_cache_key to every compatible API.
- patch: Make agent call aborts authoritative and close event observers at the target action boundary.

## 1.12.0

- minor: Add invocation-scoped event observation for agent calls with ordered delivery and cancellation-safe cleanup.

## 1.11.2

- patch: Allow agent RPC calls to opt out of wall-clock timeouts while retaining abort-signal cancellation.

## 1.11.1

- patch: Route local agent-to-agent calls through target mailboxes and propagate timeout and abort configuration through RPC proxies.

## 1.11.0

- minor: Add provider-level cache_key for prefix-cache affinity routing: OpenAI maps to prompt_cache_key, Workers AI maps to x-session-affinity header.

## 1.10.0

- minor: Add model input capability metadata and project rich tool-result history at request boundaries, preserving native multimodal results, adapting chat-compatible vision models, and explicitly omitting unsupported content for text-only models.

## 1.9.5

- patch: Preserve OpenAI-compatible tool-call extension metadata across streamed agent turns so Gemini thought signatures survive function-call loops.

## 1.9.4

- patch: Normalize Google tool schemas to Gemini's supported subset so free-form object parameters do not reject the entire model request.

## 1.9.3

- patch: Persist replay events incrementally with bounded retention, preserve event IDs across restarts, and return structured JSON for invalid agent actions.

## 1.9.2

- patch: Wait for every parallel tool cancellation lifecycle event before terminating the stream.

## 1.9.1

- patch: Keep SSE replay and live delivery strictly ordered across reconnects.

## 1.9.0

- minor: Add a public deterministic faux provider for testing generation, streaming, tool loops, and live agents without network calls.

## 1.8.1

- patch: Add injected tool execution context with abort, metadata, identity, and typed progress events.

## 1.8.0

- minor: Add automatic prompt caching telemetry for OpenAI, Anthropic, DeepSeek, and Google providers.

## 1.7.55

- patch: Add first-class multimodal tool-result content with provider mappings and persistence support.

## 1.7.54

- patch: Stream provider tool-call start and argument delta events.

## 1.7.53

- patch: Stream correlated tool call readiness, execution, and normalized result events.

## 1.7.52

- patch: Expose a replayable typed event stream for text, reasoning, and generation lifecycle events.

## 1.7.51

- patch: Execute same-step tool calls concurrently while preserving ordered results and hook behavior.

## 1.7.50

- patch: Report provider usage per model step and return the final step usage from generation results.

## 1.7.49

- patch: Keep SSE event broadcasts isolated when a client disconnects mid-write.

## 1.7.48

- patch: Use certifi-backed TLS verification for aiohttp and httpx transports.

## 1.7.47

- patch: Expose explicit per-step and cumulative token usage on step results and events.

## 1.7.46

- patch: Keep SSE streaming chat connections alive with internal heartbeat comments and emit structured logged error events across server adapters.

## 1.7.45

- patch: Add provider-call retry policy with retry status events and conservative transient error classification, and make abort signals actively cancel in-flight provider, stream, embedding, retry sleep, and async tool work.

## 1.7.44

- patch: Persist assistant reasoning across tool loops and roundtrip provider-native thinking state so agents preserve in-flight plans between tool calls.

## 1.7.43

- patch: fix: deepseek reasoning and content serialization

## 1.7.42

- patch: fix: ephemeral agent events

## 1.7.41

- patch: Add replay=False support for emitted agent events so ephemeral UI commands are delivered live without being replayed on reconnect.

## 1.7.40

- patch: Preserve SSE event ids during replay so last_event_id recovery remains lossless.

## 1.7.39

- patch: Normalize injected hook messages and add safe transport cleanup while introducing typed agent runtime hooks.

## 1.7.38

- patch: Persist live turn history incrementally and keep aborted turns in message history instead of rolling them back.

## 1.7.37

- patch: Strip data URL prefixes from Google inline image inputs so Gemini providers receive raw base64 image data.

## 1.7.36

- patch: Preserve image attachments in the OpenAI Responses message conversion path so multimodal chat requests reach the model correctly.

## 1.7.35

- patch: Add live agent turns, improve chat request passthrough, and restructure the documentation around a clearer learning path.

## 1.7.34

- patch: Ignore malformed provider response fragments while parsing generated and streamed output.

## 1.7.33

- patch: Include Google thought parts when normalized reasoning budgets are enabled.

## 1.7.32

- patch: Forward OpenAI Responses reasoning summaries in streaming tool fallbacks.

## 1.7.31

- patch: Tolerate null delta and function fragments in OpenAI-compatible streams.

## 1.7.30

- patch: Tolerate null tool-call fragments in OpenAI-compatible streams.

## 1.7.29

- patch: Route OpenAI reasoning-with-tools requests through the Responses API.

## 1.7.28

- patch: Add normalized reasoning controls and provider-level token compatibility
- patch: Expose provider thinking events across streaming and agents.

## 1.7.27

- patch: Add normalized reasoning controls and provider-level token compatibility

## 1.7.26

- patch: Add a Cloudflare Workers AI provider using the OpenAI-compatible API

## 1.7.25

- patch: Harden Cloudflare env binding handling and serialize tool parts in the messages endpoint

## 1.7.24

- patch: Persist tool call, tool result, and intermediate assistant messages in agent storage

## 1.7.23

- patch: Improve tool schema inference for nested types and align docs

## 1.7.22

- patch: release

## 1.7.21

- patch: release

## 1.7.20

- patch: Fix Cloudflare adapter to parse URL path for action type in invoke requests

## 1.7.19

- patch: Add HTTP transport abstraction for Cloudflare Workers multi-runtime support

## 1.7.18

- patch: release

## 1.7.17

- patch: release

## 1.7.16

- patch: Add pyodide-http patching to Cloudflare example to enable correct networking
- patch: fix(cloudflare): resolve SSL support and WebSocket proxy errors in Cloudflare Workers

## 1.7.15

- patch: release

## 1.7.14

- patch: release

## 1.7.13

- patch: Fix Cloudflare headers extraction using js.Object.fromEntries() to avoid iteration issues

## 1.7.12

- patch: Prevent 'borrowed proxy destroyed' error by not storing raw request in ConnectionContext
- patch: Use ssl module import check for robust Cloudflare runtime detection

## 1.7.11

- patch: Fix ConnectionContext initialization in Cloudflare adapter to match the defined signature

## 1.7.10

- patch: Fix Cloudflare WebSocketPair unpacking using .object_values() for compatibility with Pyodide

## 1.7.9

- patch: Centralize aiohttp session creation in BaseProvider to handle Cloudflare SSL support across all providers
- patch: Fix Cloudflare Worker SSL error by disabling SSL verification in Google provider when running in Cloudflare
- patch: Improve Cloudflare runtime detection using sys.platform check and add error logging to Cloudflare adapter

## 1.7.8

- patch: Update Cloudflare emit handler to support SSE broadcasting alongside WebSockets

## 1.7.7

- patch: Fix Cloudflare adapter to correctly inherit class-level model definitions on Agent subclasses
- patch: Implement Cloudflare WebSocket emit handler to enable real-time event broadcasting

## 1.7.6

- patch: Fix Cloudflare Response initialization by explicitly converting options to JS objects

## 1.7.5

- patch: Fix Cloudflare Durable Object stub retrieval using getByName

## 1.7.4

- patch: Add Cloudflare Durable Objects support for stateful agents

## 1.7.3

- patch: Complete unified transport layer implementation
    
    - Implement AgentRegistry for multi-agent routing
    - Add HTTPTransport for remote agent communication
    - Create RemoteAgent client proxy for seamless remote calls
    - Add serverless adapters (FastAPI, Vercel, AWS Lambda)
    - Refactor AgentServer to use registry-based routing
    - Add comprehensive battle test demonstrating distributed workflow
    - Fix Python 3.9 compatibility issues

## 1.7.2

- patch: Refactored agent communication to a fluent, type-safe RPC API and fixed event broadcasting to WebSocket/SSE clients in AgentServer.

## 1.7.1

- patch: feat(agents): unify agents around the v2 architecture and reorganize the import structure for better modularity.

## 1.7.0

- minor: feat: add embeddings support with embed() and embed_many() functions for text vectorization

## 1.6.4

- patch: Added embed and embed_many functions

## 1.6.3

- patch: feat(transport): implemented a durable event replay mechanism

## 1.6.2

- patch: feat(transport): implemented a durable event replay mechanism

## 1.6.1

- patch: feat(transport): implemented a safer transport transport mechanism

## 1.6.0

- minor: refactor(agents): implement mailbox pattern and expand server endpoints

## 1.5.0

- minor: Added xai, groq, deepseek and openrouter as openai compat endpoints

## 1.4.0

- minor: feat: added multi-tenacy kinda logic for websocket and sse

## 1.3.0

- minor: Added support for Stateful agents. Agent base class support persistence, message history, and lifecycle hooks

## 1.2.0

- minor: Experimental MCP support, with stdio, sse and streamable http transport

## 1.1.0

- minor: Refactor tool definition to use `@tool` decorator and `Field` for parameters, updating examples and adding new tests and agent

## 1.0.0

- major: Added tool calling support

## 0.0.3

- patch: docs: added project urls

## 0.0.2

- patch: docs: add comprehensive usage guide and provider configuration details

## 0.0.1

- patch: Refactor providers to use base class fetching and fix OpenAI image fetching
