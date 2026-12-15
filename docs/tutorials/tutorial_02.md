# Tutorial 2 — Real-time token streaming

> **Goal**: display tokens as they are generated, in two different ways.
> **Reference file**: [`examples/02_streaming_chat.cr`](../../examples/02_streaming_chat.cr)
> **Prerequisites**: Tutorial 1. An `OPENAI_API_KEY` for live network calls.

```bash
export OPENAI_API_KEY=sk-...
crystal run examples/02_streaming_chat.cr
```

---

## 1. Why two streaming modes?

`langchain.cr` offers two ways to consume the same SSE stream:

1. **Block-based** (`stream`) — synchronous-looking, ideal for CLIs: each
   fragment arrives in a block, and the method returns the fully reassembled
   response at the end.
2. **CSP channel** (`stream_channel`) — a producer in a fiber, consumed
   whenever you like: the right fit for web UIs or multiplexing streams.

Neither ever blocks the main thread: network I/O runs on the Crystal fiber
event loop.

## 2. Mode 1 — block-based streaming

```crystal
full_response = model.stream(messages) do |chunk|
  print chunk.content
  STDOUT.flush
end
```

- each `chunk` is a `Core::AIMessageChunk`; `chunk.content` is the text
  fragment of this turn;
- if the model streams tool calls, the corresponding fragments arrive in
  `chunk.tool_call_chunks` and are **merged by index**: the returned
  `AIMessage` carries complete, ready-to-use `tool_calls`;
- the return value is the full `AIMessage` (content + tool_calls +
  `usage` — requested via `stream_options.include_usage` on OpenAI,
  disable with `stream_usage: false`);
- `model.stream(messages, config)` applies `config.timeout` between two
  stream reads; an error reported mid-stream (e.g. Anthropic
  `overloaded_error`) raises the typed error instead of returning a
  truncated answer.

## 3. Mode 2 — channel-based streaming

```crystal
channel = model.stream_channel(messages)
while chunk = channel.receive?
  print chunk.content
  STDOUT.flush
end
```

`receive?` returns `nil` when the channel is **closed** — that is the
normal end-of-stream signal. If the stream fails (invalid key, network
drop...), the chunks already emitted are delivered, then `receive?`
**re-raises the original exception** (e.g. `Errors::AuthenticationError`):
a failure is never mistaken for a normal end, and the producer fiber does
not crash the process. Same guarantee for `(prompt | model | parser).stream`.

## 4. Expected output

```
== 1. Streaming via a block (real-time iterator) ==
On the edge of a reef lived a proud crab, who one day found a pearl...
Full reassembled response (312 bytes).

== 2. Streaming via a Crystal Channel (CSP producer / consumer) ==
...
Channel closed.
```

## 5. Under the hood

- The provider opens a `POST /chat/completions` request with `"stream": true`
  and parses the `text/event-stream` stream line by line (`SSEReader`).
- Tool call fragments arrive split (the `id` and `name` on the first
  fragment, arguments concatenated fragment by fragment) —
  `OpenAICompatibleChatModel#stream` reassembles them before building the
  final `AIMessage`.
- On the Anthropic side, `AnthropicChatModel#stream` translates the
  `text_delta` / `input_json_delta` events behind the same interface:
  **consumer code does not change by one byte** across providers.

## 6. Streaming a composed LCEL CHAIN

Streaming also flows through `prompt | model | parser` chains —
`chain.stream` delivers parsed tokens as they arrive:

```crystal
chain = prompt | model | LangChain::Core::StringOutputParser.new
chain.stream({"city" => "Paris"}) { |token| print token }
```

How it works:

- **delta fast-path**: the model produces a fragment stream
  (`chunk_producer?`), the parser consumes it (`chunk_consumer?`) — a
  Crystal channel bridges the two, each model delta becomes a `String` at
  the consumer;
- stages without delta semantics (prompts, lambdas...) **degrade
  gracefully** (single emission) — `chain.stream` works on ANY
  composition, never failing;
- JSON parsers aggregate then emit the final result ONCE (partial JSON
  can't be parsed); `StringOutputParser` emits each piece as it arrives.

## 7. Going further

- Aggregate chunks manually: `chunk1 + chunk2` (the `+` operator on
  `AIMessageChunk` concatenates content and tool fragments).
- Combine with tutorial 5: an agent streaming its ReAct loop
  (`agent.run_stream`, see tutorial 5 §7).

**Previous**: [Tutorial 1](tutorial_01.md) · **Next**: [Tutorial 3 — LCEL](tutorial_03.md)
