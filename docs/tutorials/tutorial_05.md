# Tutorial 5 — Autonomous ReAct agent with Tool Calling

> **Goal**: give the model tools to call and let it loop until the final answer.
> **Reference file**: [`examples/05_tool_calling_agent.cr`](../../examples/05_tool_calling_agent.cr)
> **Prerequisites**: Tutorials 1-4. An `OPENAI_API_KEY` for execution — tool declaration is verified at compile time.

```bash
export OPENAI_API_KEY=sk-...
crystal run examples/05_tool_calling_agent.cr
```

---

## 1. The three building blocks

1. **A typed tool** (`TypedTool`): the model sees its JSON schema, the call
   arrives **already deserialized** into a Crystal struct.
2. **A registry** (`ToolRegistry`): a tool collection plus safe execution.
3. **The agent** (`ToolCallingAgent`): the ReAct loop — the model requests a
   tool, the agent runs it, feeds the result back, and repeats.

## 2. Declaring a tool

```crystal
struct ConversionArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter amount : Float64
  getter from : String
  getter to : String
end

class CurrencyConverterTool < LangChain::Core::TypedTool(ConversionArgs)
  def name : String
    "convert_currency"
  end

  def description : String
    "Converts an amount between two currencies (EUR, USD, JPY, GBP)."
  end

  def execute(args : ConversionArgs) : String
    rate = case {args.from.upcase, args.to.upcase}
           when {"EUR", "USD"} then 1.08
           when {"USD", "EUR"} then 0.92
           else                     1.0
           end
    converted = (args.amount * rate).round(2)
    "#{args.amount} #{args.from} is equivalent to #{converted} #{args.to}"
  end
end
```

The schema sent to the model is **generated at compile time** (tutorial 4).
On the execution side:

- valid arguments → `execute` receives a `ConversionArgs`;
- invalid JSON or missing field → `Errors::ToolExecutionError` (never a
  parsing exception leaking into the agent).

Inside an agent, these errors **do not abort it**: with
`handle_tool_errors: true` (default), a `ToolExecutionError` (invalid
arguments, tool failure, MCP `isError` result) or a `ToolNotFoundError`
(hallucinated tool — the list of available tools is appended) is sent back
to the model as a `ToolMessage` flagged `status: Error`
(`tool_msg.error? == true`; forwarded to Anthropic as
`tool_result.is_error`), and it fixes its call on the next turn.
Infrastructure failures (MCP transport, timeouts, API errors) always
propagate; `handle_tool_errors: false` restores propagation of every error.

For a throwaway tool without a struct: `LambdaTool.new("name", "description") { |args_json| ... }`.

### Strict tools (arguments guaranteed schema-conformant)

By default, the model *tries* to follow the schema. In strict mode, the
provider **constrains** it (constrained decoding): always-conformant
arguments, always-valid tool names:

```crystal
# class-based: mutable flag
tool = CurrencyConverterTool.new
tool.strict = true

# DSL: named parameter
tool = LangChain::Core::TypedLambdaTool(ConversionArgs).new(
  "convert", "Converter", strict: true) { |args| "..." }
```

The library adapts the schema per provider: OpenAI receives
`function.strict` with the Structured Outputs shape (all required, nilables
as `["T", "null"]` unions), Anthropic receives `strict: true` with the
omission shape (optional fields by absent key). For a raw-schema
`LambdaTool`, conformance to the supported subset is your responsibility.

## 3. Assembling the agent

```crystal
tools = LangChain::Core::ToolRegistry.new
tools.register(CurrencyConverterTool.new)

memory = LangChain::Memory::WindowBufferMemory.new(k: 6)

agent = LangChain::Agents::ToolCallingAgent.new(
  model: LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini", api_key: ENV["OPENAI_API_KEY"]? || "dummy"),
  tools: tools,
  history: memory,
)
```

### Persisting the conversation across restarts

Swap the volatile memory for `FileChatHistory`: every message is persisted
immediately (atomic write — a crash never corrupts the previous file), and
the constructor reloads the history if the file exists:

```crystal
memory = LangChain::Memory::FileChatHistory.new("conversation.json")
# variant: the file keeps EVERYTHING, context exposes only the last 20
memory = LangChain::Memory::FileChatHistory.new("conversation.json", window: 20)
```

The file keeps the full history (source of truth); `add_messages` and
`from_json` (importing a conversation) are written in ONE atomic rewrite —
a failure leaves the previous history intact; `messages` returns a copy. A
corrupted file raises
an explicit `Errors::PersistenceError` — no silent loss.

### Forcing the calling behavior (`tool_choice`)

By default the model alone decides whether to call a tool. `tool_choice`
constrains that decision:

```crystal
# the model MUST call a tool (no plain-text answer)
agent = LangChain::Agents::ToolCallingAgent.new(
  model: model, tools: tools,
  tool_choice: LangChain::Core::ToolChoice.required,
)

# a specific tool is forced
agent = LangChain::Agents::ToolCallingAgent.new(
  model: model, tools: tools,
  tool_choice: LangChain::Core::ToolChoice.tool("convert_currency"),
)
```

Inside an agent, a constraining choice (`required`, forced tool) only
applies to the **first turn**: following turns fall back to `auto` (keeping
`disable_parallel_tool_use`), otherwise the model could never produce its
final answer. `auto` applies to every turn.

Without an agent, directly on the model (returns a bound copy):

```crystal
bound = model.bind_tools(tools, LangChain::Core::ToolChoice.auto)
```

To cap each turn to a **single tool call** (useful when tools have
non-idempotent side effects):

```crystal
LangChain::Core::ToolChoice.auto(disable_parallel_tool_use: true)
```

The per-provider mapping is handled by the library (`required` becomes
`"required"` for OpenAI, `{"type": "any"}` for Anthropic, etc.). Forcing a
tool that is not in the registry raises an `ArgumentError` right away — no
opaque API 400.

## 4. The ReAct loop

```crystal
answer = agent.run("How much is 150 EUR in USD?")
puts answer.content
```

Internal flow:

```
┌─ iteration 1: model → AIMessage(tool_calls: [convert_currency(150, EUR, USD)])
│                the agent runs the tool → ToolMessage("150.0 EUR is equivalent to 162.0 USD")
├─ iteration 2: the model sees the result → AIMessage("150 EUR is equivalent to 162 USD")
└─ no more tool_calls → final answer returned
```

Safety nets:

- **`max_iterations`** (default 15): beyond that,
  `Errors::AgentMaxIterationsError` — a looping agent never spins forever;
- **`history`**: the `WindowBufferMemory` keeps only the last `k` messages —
  conversation context persists across `run` calls without blowing up the
  token window.

```crystal
agent.run("And in JPY?")   # the model remembers the previous amount
```

## 5. Middlewares: intercepting each step

```crystal
class TraceMiddleware < LangChain::Agents::AgentMiddleware
  def before_step(state : LangChain::Agents::AgentState)
    puts "[iteration #{state.iteration}] #{state.messages.size} messages"
  end

  def after_step(state : LangChain::Agents::AgentState, step : LangChain::Core::Message)
    # logging, business guardrails, latency tracking...
  end
end

agent = LangChain::Agents::ToolCallingAgent.new(
  model: model, tools: tools,
  middlewares: [TraceMiddleware.new] of LangChain::Agents::AgentMiddleware,
  history: memory,
)
```

The run's `RunnableConfig` is exposed to middlewares through `state.config`
(`tags`, `metadata` for tracing) and forwarded to every model call
(`timeout`): `agent.run("...", config: config)`,
`agent.run_stream("...", config: config) { ... }`, or
`executor.invoke("...", config)` in LCEL.

## 6. The agent as an LCEL chain

`AgentExecutor` wraps the agent as a `Runnable(String, AIMessage)`:

```crystal
executor = LangChain::Agents::AgentExecutor.new(agent, system_prompt: "Be factual")
chain = executor | LangChain::Core::StringOutputParser.new | LangChain::Core::LambdaRunnable(String, String).new(&.upcase)
```

## 7. Streaming the ReAct loop

`run_stream` delivers the agent's execution as it happens through
`AgentStreamEvent`s:

```crystal
events = [] of LangChain::Agents::AgentStreamEvent
final = agent.run_stream("How much is 150 EUR in USD?") do |event|
  case event.kind
  when .text_delta?         then print event.delta            # model tokens
  when .tool_call_requested? then puts "→ tool: #{event.tool_call.not_nil!.name}"
  when .tool_result?        then puts "  = #{event.tool_result}"
  when .final?              then puts "✓ #{event.final_message.not_nil!.content}"
  end
end
```

Event flow for a two-step run: text deltas ("Let me look..."),
`ToolCallRequested`, `ToolResult`, deltas of the final answer, then `Final`
with the complete `AIMessage` (also the return value). Memory, middlewares
and guard rails (max iterations) behave exactly like `run`. A tool error
sent back to the model is emitted as a `ToolResult` with
`event.tool_error? == true`; a propagated error (`AgentMaxIterationsError`,
API error...) leaves already-emitted events valid. `AgentExecutor#run_stream` delegates to the
agent.

**Previous**: [Tutorial 4](tutorial_04.md) · **Next**: [Tutorial 6 — local Ollama](tutorial_06.md)
