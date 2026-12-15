# langchain.cr 🦜️🔗

Idiomatic, strongly typed, and ultra-performant implementation of **LangChain** in the [Crystal](https://crystal-lang.org) language.

`langchain.cr` lets you build applications powered by LLMs, composable LCEL pipelines, high-performance RAG, and autonomous agents with tool calling.

See the overall architecture plan in [migration.md](migration.md) and the detailed technical blueprint in [implementation.md](implementation.md).

## Key Points

- **Native concurrency with Fibers & Channels (CSP)**: no `async/await` or `invoke`/`ainvoke` split. The code reads as synchronous while being 100% non-blocking under the hood.
- **Zero-overhead serialization**: powered by the compiler-native `JSON::Serializable` (no heavyweight dependency like Pydantic).
- **Compile-time typed LCEL pipelines**: chaining with the pipe operator `|` (`prompt | model | parser`) statically validated by the compiler via `Runnable(Input, Output)`.
- **Smooth SSE streaming**: line-by-line consumption, in chunks or via channels, via `HTTP::Client`.
- **Declarative tool generation**: macros to produce JSON Schema schemas compatible with OpenAI/Anthropic without complex runtime metaprogramming.

## Installation

1. Add the dependency to your `shard.yml`:

   ```yaml
   dependencies:
     langchain:
       github: rajdeenoo/langchain.cr
   ```

2. Install the shards:

   ```bash
   shards install
   ```

## Tutorials

Browse the shard step by step — each tutorial builds on a runnable example from `examples/`:

| # | Title |
|---|---|
| 1 | [Simple chat](docs/tutorials/tutorial_01.md) |
| 2 | [Real-time streaming](docs/tutorials/tutorial_02.md) |
| 3 | [Typed LCEL chains](docs/tutorials/tutorial_03.md) |
| 4 | [Structured output](docs/tutorials/tutorial_04.md) |
| 5 | [ReAct agent & tools](docs/tutorials/tutorial_05.md) |
| 6 | [Local Ollama](docs/tutorials/tutorial_06.md) |
| 7 | [RAG pipeline](docs/tutorials/tutorial_07.md) |
| 8 | [MCP tools](docs/tutorials/tutorial_08.md) |

## Quick Start

### 1. Typed LCEL Chain

```crystal
require "langchain"

prompt = LangChain::Core::PromptTemplate.from_template("Translate into English: {text}")
model = LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini")
parser = LangChain::Core::StringOutputParser.new

chain = prompt | model | parser
puts chain.invoke({"text" => "Hello world"})
```

### 2. In-Memory RAG Document Retrieval

```crystal
require "langchain"

docs = [
  LangChain::Core::Document.new("Crystal offers C-like performance with Ruby-inspired syntax."),
  LangChain::Core::Document.new("LangChain lets you compose chains and agents."),
]

embeddings = LangChain::Providers::OpenAIEmbeddings.new
store = LangChain::RAG::InMemoryVectorStore.from_documents(docs, embeddings)
retriever = store.as_retriever(k: 1)

top_docs = retriever.invoke("Crystal syntax")
puts top_docs.first.page_content
```

### 3. Autonomous ReAct Agent (Tool Calling)

```crystal
require "langchain"

struct SearchArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema
  getter query : String
end

class SearchTool < LangChain::Core::TypedTool(SearchArgs)
  def name : String; "search"; end
  def description : String; "Search the web"; end
  def execute(args : SearchArgs) : String
    "Result for \#{args.query}: Crystal 1.18 is available."
  end
end

tools = LangChain::Core::ToolRegistry.new
tools.register(SearchTool.new)

agent = LangChain::Agents::ToolCallingAgent.new(
  model: LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini"),
  tools: tools,
  history: LangChain::Memory::WindowBufferMemory.new(k: 5)
)

response = agent.run("What is the latest version of Crystal?")
puts response.content
```

## Examples & Benchmarks

- **Runnable examples**: explore the 9 ready-to-use examples in [`examples/`](examples/).
- **Measured benchmarks**: throughput, latency, and overhead measurements published in [`benchmarks/README.md`](benchmarks/README.md).

## Roadmap

The project follows the detailed roadmap in [implementation.md](implementation.md):
- [x] Shard initialization & architectural specifications
- [x] Phase 0: Core & Typed Contracts (`Messages`, `Prompts`, `Runnable`, `Parsers`) — *44 specs*
- [x] Phase 1: Models & Providers (`OpenAI`, `Ollama`, `Anthropic`, `ClientPool`, SSE) — *69 specs*
- [x] Phase 2: Tools & Structured Output (`TypedTool`, `WithJsonSchema`, `ToolRegistry`) — *84 specs*
- [x] Phase 3: RAG & Document Splitting (`Splitters`, `Embeddings`, `InMemoryVectorStore`) — *109 specs*
- [x] Phase 4: Autonomous Agents & Orchestration (`ToolCallingAgent`, ReAct loop, Middlewares, MCP) — *123 specs*
- [x] Phase 5: Documentation, Examples (9 examples) & Measured Benchmarks
- [x] `tool_choice`: tool-call policy (`auto`/`none`/`required`/forced tool, `disable_parallel_tool_use`) on OpenAI-compatible providers, Anthropic, and agents
- [x] `response_format`: JSON mode & native structured outputs (OpenAI `json_object`/`json_schema`, Anthropic `output_config`) + native mode of `StructuredOutputRunnable`
- [x] strict tools: `strict?` flag (constrained decoding — OpenAI `function.strict`, Anthropic `tools[].strict`), provider-adapted schemas (null unions / omission)
- [x] composed LCEL streaming: `chain.stream` — delta fast-path (`chunk_producer?`/`chunk_consumer?` per channel), universal degraded fallback, `StringOutputParser` deltas
- [x] ReAct loop streaming: `agent.run_stream` + `AgentStreamEvent` (deltas, tool calls, results, final)
- [x] self-repairing retry: `StructuredOutputRunnable(model, repair_attempts:)` re-injects the faulty response + parsing error into the model
- [x] LCEL callbacks/tracing: `RunnableEvent` (Start/End/Error) + `CallbackHandler`/`Tracer`, span tree per stage in `Chain#invoke`
- [x] RAG metadata filters: `MetadataFilter` (equality AND), pre-filtering before embedding, `as_retriever(k:, filter:)`
- [x] history persistence: `FileChatHistory` (atomic JSON, optional "full file / windowed view" window, `PersistenceError`)
- [x] `MessagesPlaceholder` (history in a `ChatPromptTemplate`, `with_history`) and literal braces `{{ }}` in templates
- [x] robustness: streaming errors propagated to the consumer (`ChunkChannel`) and raised on SSE `error` events, tool errors returned to the model (`handle_tool_errors`, `ToolMessage#status`), `RunnableConfig` propagated to streaming and agents, streaming `usage`
- [x] `JSON::Serializable`-faithful schemas (`key:`, `ignore`), array `items`, enums; splitters with preserved separators (`keep_separator`)
- [x] MCP client: single reader (resynchronization after timeout), responses to server requests (`ping`), `nextCursor` pagination

## License

MIT
