# Architectural Analysis & Migration Plan: `langchain` (Python) → `langchain.cr` (Crystal)

This document formalizes the technical analysis of the official Python `langchain` repository (located in the workspace) and defines the target architecture, the idiomatic choices, and the roadmap for designing **`langchain.cr`**, a reference Crystal shard for the AI orchestration and autonomous agents ecosystem.

---

## 1. Audit & Findings from the Python Project (`langchain`)

### 1.1 Anatomy of the Python Monorepo

Inspection of `/home/raj/Documents/code/perso/langchain` reveals the overhaul undertaken by the LangChain team toward its 1.x / modularized version:

```
langchain/
├── libs/
│   ├── core/               # langchain-core (v1.7.0): Pure abstractions, interfaces, LCEL
│   ├── langchain_v1/       # langchain (v1.0+): Modern orchestration, stateful agents, MCP
│   ├── langchain/          # langchain_classic: Legacy backward compatibility (v0 chains, AgentExecutor v0)
│   ├── text-splitters/     # Document splitting (Recursive, Markdown, Code, HTML)
│   ├── partners/           # 15+ provider packages (openai, anthropic, ollama, deepseek, etc.)
│   └── standard-tests/     # Cross-provider conformance test suite
```

### 1.2 What LangChain Got Right (To Preserve and Transpose)

1. **The Universal Message Data Model**:
   - Clear hierarchy: `SystemMessage`, `HumanMessage`, `AIMessage` (carrying `tool_calls` and token usage), `ToolMessage` (tool execution result).
   - Support for multimedia blocks (text, image, document) and streaming chunks (`AIMessageChunk`).
2. **LCEL (LangChain Expression Language)**:
   - Functional composition via the pipe operator `|` (`prompt | model | parser`).
   - Unified `Runnable` abstraction providing a standardized interface for all the links in the chain.
3. **The Modern Tool Calling Paradigm**:
   - Abandonment of the old prompt parsers based on regular expressions (pure text ReAct) in favor of structured tool invocation (*native LLM function / tool calling*).
4. **Decoupled RAG Architecture**:
   - Strict separation: `Document` → `TextSplitter` → `Embeddings` → `VectorStore` → `Retriever`.

### 1.3 Technical Debt & Design Flaws of the Python Version (To Avoid)

1. **The Async/Sync Duality ("Function Coloring")**:
   - In Python, every component must implement two variants: `invoke`/`ainvoke`, `stream`/`astream`, `batch`/`abatch`. This doubles the API surface and complicates maintenance.
2. **Pydantic Overhead and Costly Runtime Validation**:
   - Every data transfer undergoes Pydantic dynamic validations and conversions, degrading latency during intense streaming flows or high-frequency RAG.
3. **Excessive Complexity of `Runnable`**:
   - `langchain_core/runnables/base.py` exceeds 240 KB and contains dozens of complex internal classes (binding, fallbacks, retry, mapping, router, tracers) that are often difficult to debug.
4. **Extreme Dependency Fragmentation**:
   - Dispersion across more than 20 standalone PyPI packages complicates version management for end users.
5. **Bulky Legacy Code (`langchain_classic`)**:
   - Dozens of old monolithic chains (`RetrievalQA`, `LLMChain`, `ConversationChain`) have been replaced by simple LCEL compositions and must **not** be ported.

---

## 2. Design Decisions & Crystal Best Practices

### 2.1 The Idiomatic Pillars of `langchain.cr`

| Pillar | Python Reality | Idiomatic Crystal Solution (`langchain.cr`) |
|---|---|---|
| **Concurrency** | `asyncio` split (`async def` vs `def`) | **Native Fibers + Channels (CSP)**: Synchronously styled code, but 100% non-blocking I/O via the Crystal event loop. A single `invoke` method. |
| **Typing & Data** | Pydantic v2 (runtime validation) | **Strict static typing + `JSON::Serializable`**: Zero runtime cost for validation, verification at compile time. |
| **LCEL** | `__or__` operator with lax `Any` typing | **Strict generics `Runnable(Input, Output)`**: `A | B` only compiles if A's output type matches B's input type. |
| **Streaming** | Async generators (`AsyncIterator`) | **Iterator blocks or Crystal Channels**: `model.stream(prompt) { \|chunk\| ... }` or return a `Channel(AIMessageChunk)`. |
| **Tools** | Schemas inspected via dynamic reflection | **Compile-time Crystal macros**: Automatic generation of the OpenAI/Anthropic-compliant JSON Schema from struct/method types. |
| **Packaging** | Scattering across dozens of repositories | **Single modular shard** with clean namespaces and selective inclusion (`require "langchain/providers/openai"`). |

### 2.2 Zero Unnecessary Dependencies

Crystal has a remarkable standard library (`http/client`, `json`, `yaml`, `uri`, `log`, `spec`, `fiber`). `langchain.cr` will primarily rely on the stdlib without introducing superfluous shards.

---

## 3. Technical Mapping Matrix

### 3.1 Core Abstractions

```
┌────────────────────────────────────────────────────────┐
│                   LangChain (Python)                   │
└────────────────────────────────────────────────────────┘
                           │
       ┌───────────────────┼───────────────────┐
       ▼                   ▼                   ▼
 langchain-core       langchain_v1     text-splitters
       │                   │                   │
       ▼                   ▼                   ▼
┌────────────────────────────────────────────────────────┐
│                      langchain.cr                      │
│                                                        │
│  LangChain::Core        LangChain::Agents              │
│  ├── Messages           ├── ToolCallingAgent           │
│  ├── Prompts            └── Middleware                 │
│  ├── Runnables (LCEL)                                  │
│  ├── ChatModels         LangChain::RAG                 │
│  ├── Tools              ├── Splitters (Recursive, MD)  │
│  └── Parsers            ├── Embeddings & VectorStore   │
│                         └── InMemoryStore              │
│  LangChain::Providers                                  │
│  ├── OpenAI / Ollama / Anthropic / OpenRouter          │
└────────────────────────────────────────────────────────┘
```

### 3.2 Message Models

```crystal
module LangChain
  enum MessageRole
    System
    User
    Assistant
    Tool
  end

  abstract struct Message
    include JSON::Serializable

    getter role : MessageRole
    getter content : String

    def initialize(@role : MessageRole, @content : String)
    end
  end

  struct SystemMessage < Message
    def initialize(content : String)
      super(MessageRole::System, content)
    end
  end

  struct HumanMessage < Message
    def initialize(content : String)
      super(MessageRole::User, content)
    end
  end

  struct ToolCall
    include JSON::Serializable
    getter id : String
    getter type : String = "function"
    getter function : FunctionCall

    struct FunctionCall
      include JSON::Serializable
      getter name : String
      getter arguments : String # JSON format
    end
  end

  struct AIMessage < Message
    getter tool_calls : Array(ToolCall)?
    getter usage : TokenUsage?

    def initialize(content : String, @tool_calls : Array(ToolCall)? = nil, @usage : TokenUsage? = nil)
      super(MessageRole::Assistant, content)
    end
  end

  struct ToolMessage < Message
    getter tool_call_id : String

    def initialize(content : String, @tool_call_id : String)
      super(MessageRole::Tool, content)
    end
  end
end
```

### 3.3 Typed LCEL in Crystal: `Runnable(Input, Output)`

In Crystal, the LCEL pattern is robustly modeled with generic types:

```crystal
module LangChain
  module Runnable(Input, Output)
    abstract def invoke(input : Input, config : Config? = nil) : Output

    # Concurrent batch execution via Fibers
    def batch(inputs : Enumerable(Input), max_concurrency : Int32 = 5) : Array(Output)
      channel = Channel(Tuple(Int32, Output)).new
      results = Array(Output?).new(inputs.size, nil)

      inputs.each_with_index do |input, index|
        spawn do
          channel.send({index, invoke(input)})
        end
      end

      inputs.size.times do
        index, output = channel.receive
        results[index] = output
      end

      results.map(&.not_nil!)
    end

    # Pipeline composition: `self | next_runnable`
    def |(other : Runnable(Output, NextOutput)) forall NextOutput
      Chain(Input, Output, NextOutput).new(self, other)
    end
  end

  class Chain(Input, Middle, Output)
    include Runnable(Input, Output)

    def initialize(@first : Runnable(Input, Middle), @second : Runnable(Middle, Output))
    end

    def invoke(input : Input, config : Config? = nil) : Output
      middle_output = @first.invoke(input, config)
      @second.invoke(middle_output, config)
    end
  end
end
```

> [!TIP]
> If you try to bind a `PromptTemplate` producing an `Array(Message)` to a `StringParser` expecting a `String`, the Crystal compiler raises a clear compile-time error indicating the type mismatch, eliminating any runtime crash.

### 3.4 Tool Declaration DSL via Macros

Instead of parsing Python docstrings with regex, Crystal makes it possible to extract the signature at compile time:

```crystal
abstract class LangChain::Tool
  abstract def name : String
  abstract def description : String
  abstract def parameters_schema : JSON::Any
  abstract def call(args_json : String) : String
end

# Example macro-based implementation:
class WeatherTool < LangChain::Tool
  def name : String
    "get_weather"
  end

  def description : String
    "Get current weather information for a specified location."
  end

  # Automatically generated schema, or described in a typed way
  def parameters_schema : JSON::Any
    JSON.parse(%({
      "type": "object",
      "properties": {
        "location": {"type": "string", "description": "The city or locality"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"}
      },
      "required": ["location"]
    }))
  end

  # Arguments deserialized into a typed struct
  struct Params
    include JSON::Serializable
    getter location : String
    getter unit : String = "celsius"
  end

  def call(args_json : String) : String
    params = Params.from_json(args_json)
    "Weather in #{params.location}: 22° #{params.unit}, Sunny."
  end
end
```

---

## 4. Target Project Structure (`langchain.cr`)

The shard will respect the standard Crystal layout:

```
langchain.cr/
├── shard.yml
├── LICENSE
├── README.md
├── src/
│   ├── langchain.cr                          # Main entry point
│   ├── langchain/
│   │   ├── version.cr
│   │   ├── errors.cr                         # Typed exception hierarchy
│   │   ├── core/                             # langchain-core equivalent
│   │   │   ├── messages.cr
│   │   │   ├── prompt_values.cr
│   │   │   ├── prompts/
│   │   │   │   ├── prompt_template.cr
│   │   │   │   └── chat_prompt_template.cr
│   │   │   ├── runnables/
│   │   │   │   ├── runnable.cr
│   │   │   │   ├── chain.cr
│   │   │   │   ├── passthrough.cr
│   │   │   │   └── fallback.cr
│   │   │   ├── output_parsers/
│   │   │   │   ├── string_parser.cr
│   │   │   │   ├── json_parser.cr
│   │   │   │   └── serializable_parser.cr
│   │   │   ├── language_models/
│   │   │   │   ├── base_chat_model.cr
│   │   │   │   └── chat_result.cr
│   │   │   ├── embeddings/
│   │   │   │   └── base_embeddings.cr
│   │   │   ├── vectorstores/
│   │   │   │   ├── base_vector_store.cr
│   │   │   │   └── in_memory_vector_store.cr
│   │   │   ├── documents/
│   │   │   │   └── document.cr
│   │   │   └── tools/
│   │   │       ├── base_tool.cr
│   │   │       └── tool_registry.cr
│   │   ├── rag/                              # Document splitting and retrieval
│   │   │   ├── text_splitters/
│   │   │   │   ├── base_text_splitter.cr
│   │   │   │   ├── character_splitter.cr
│   │   │   │   ├── recursive_splitter.cr
│   │   │   │   └── markdown_splitter.cr
│   │   │   └── retrievers/
│   │   │       └── vector_store_retriever.cr
│   │   ├── providers/                        # LLM connectors
│   │   │   ├── openai_compatible.cr          # Reusable base
│   │   │   ├── openai.cr                     # OpenAI Chat + Embeddings
│   │   │   ├── ollama.cr                     # Local inference
│   │   │   ├── anthropic.cr                  # Claude Messages API
│   │   │   ├── deepseek.cr
│   │   │   └── groq.cr
│   │   ├── agents/                           # langchain_v1/agents equivalent
│   │   │   ├── state.cr
│   │   │   ├── middleware.cr
│   │   │   ├── tool_calling_agent.cr
│   │   │   └── agent_executor.cr
│   │   ├── memory/
│   │   │   ├── chat_message_history.cr
│   │   │   └── window_buffer_memory.cr
│   │   └── mcp/                              # Model Context Protocol support
│   │       ├── client.cr
│   │       └── protocol.cr
├── spec/
│   ├── spec_helper.cr
│   ├── core/
│   │   ├── messages_spec.cr
│   │   ├── prompts_spec.cr
│   │   ├── runnables_spec.cr
│   │   └── parsers_spec.cr
│   ├── rag/
│   │   ├── text_splitters_spec.cr
│   │   └── in_memory_vector_store_spec.cr
│   ├── providers/
│   │   ├── openai_spec.cr
│   │   └── ollama_spec.cr
│   └── agents/
│       └── tool_calling_agent_spec.cr
└── examples/
    ├── 01_simple_chat.cr
    ├── 02_streaming_cli.cr
    ├── 03_lcel_chain.cr
    ├── 04_tool_calling_agent.cr
    ├── 05_rag_in_memory.cr
    └── 06_ollama_local.cr
```

---

## 5. Detailed Specifications of the Key Components

### 5.1 Streaming Management via Server-Sent Events (SSE)

In Python, `httpx` handles streaming with complex async generators. In Crystal, the stdlib `HTTP::Client` lets you consume the response body as a continuous line-by-line stream:

```crystal
def stream(messages : Array(Message), config : RunnableConfig? = nil,
           &block : AIMessageChunk ->) : AIMessage
  payload = build_chat_payload(messages, stream: true)
  full_content = String::Builder.new
  tool_calls_accumulator = Array(ToolCall).new

  @http_client.post("/v1/chat/completions", headers: auth_headers, body: payload.to_json) do |response|
    raise APIError.new(response.status_code, "HTTP Error") unless response.success?

    response.body_io.each_line do |line|
      line = line.strip
      next if line.empty? || line == "data: [DONE]"
      next unless line.starts_with?("data: ")

      json_str = line[6..-1]
      chunk_data = StreamChunkPayload.from_json(json_str)

      delta_text = chunk_data.choices.first?.try(&.delta.content) || ""
      full_content << delta_text

      chunk = AIMessageChunk.new(delta_text)
      yield chunk
    end
  end

  AIMessage.new(full_content.to_s)
end
```

### 5.2 Structured Output without Pydantic

To constrain the model to return a strict JSON schema and obtain a typed instance in Crystal:

```crystal
def with_structured_output(target_class : T.class) forall T
  StructuredOutputRunnable(T).new(self, target_class)
end

class StructuredOutputRunnable(T)
  include Runnable(Array(Message), T)

  def initialize(@model : BaseChatModel, @target : T.class)
  end

  def invoke(input : Array(Message), config : Config? = nil) : T
    schema = generate_json_schema(T)
    # Configure JSON Schema mode or forced tool calling for the model
    ai_message = @model.invoke_with_schema(input, schema)
    T.from_json(ai_message.content)
  end
end
```

### 5.3 Simple RAG Engine & Vector Similarity in Crystal

The cosine similarity computation is implemented directly and without a C dependency:

```crystal
module LangChain::RAG
  def self.cosine_similarity(vec_a : Array(Float64), vec_b : Array(Float64)) : Float64
    dot_product = 0.0_f64
    norm_a = 0.0_f64
    norm_b = 0.0_f64

    vec_a.each_with_index do |val_a, i|
      val_b = vec_b[i]
      dot_product += val_a * val_b
      norm_a += val_a * val_a
      norm_b += val_b * val_b
    end

    return 0.0_f64 if norm_a == 0.0_f64 || norm_b == 0.0_f64
    dot_product / (Math.sqrt(norm_a) * Math.sqrt(norm_b))
  end
end
```

---

## 6. Roadmap & Phased Migration Plan

```mermaid
flowchart TD
    P0["Phase 0: Core & Typed Contracts\n(Messages, Prompts, LCEL, Parsers)"]
    P1["Phase 1: ChatModels & Providers\n(OpenAI-compatible, Ollama, Anthropic)"]
    P2["Phase 2: Tools & Structured Output\n(ToolRegistry, Macros, JSON Schema)"]
    P3["Phase 3: RAG & Document Splitting\n(Splitters, Embeddings, InMemoryStore)"]
    P4["Phase 4: Autonomous Agents & Orchestration\n(ToolCallingAgent, Middlewares, MCP)"]
    P5["Phase 5: Tooling, Specs & Documentation\n(WebMock specs, crystal doc, Examples)"]

    P0 --> P1
    P1 --> P2
    P2 --> P3
    P3 --> P4
    P4 --> P5
```

### Phase 0: Core & Typed Contracts (`langchain/core`)
- [ ] Initialize the shard (`shard.yml`, `src/` and `spec/` structure).
- [ ] Implement the messages: `Message`, `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`.
- [ ] Implement the streaming chunk: `AIMessageChunk`.
- [ ] Implement `PromptTemplate` and `ChatPromptTemplate` with safe parameter replacement (`{variable}`).
- [ ] Implement the generic `Runnable(Input, Output)` module and composition via the `|` operator.
- [ ] Implement `StringOutputParser` and `JsonOutputParser`.
- [ ] Unit tests for serialization, chain composition, and prompt assembly.

### Phase 1: LLM Abstraction & First Providers
- [ ] Define the abstract `BaseChatModel` class (`invoke`, `stream`, `batch`).
- [ ] Implement `OpenAICompatibleChatModel` with an HTTP connection pool (`HTTP::Client`).
- [ ] Implement `Providers::OpenAI` (GPT model support, chat completions, SSE streaming).
- [ ] Implement `Providers::Ollama` (local Llama 3, Mistral, Qwen models without an API key).
- [ ] Implement `Providers::Anthropic` (Messages API for Claude 3.5 Sonnet).
- [ ] Implement API error handling (`RateLimitError`, `AuthenticationError`, `InvalidRequestError`).
- [ ] Mocked integration specs (`WebMock.cr`).

### Phase 2: Tool System & Structured Output
- [ ] Define the base `Tool` class and the `ToolRegistry` tool registry.
- [ ] Provide helper macros to automatically generate the parameters' JSON schema.
- [ ] Integrate `tool_calls` into `AIMessage` and support sending the list of tools to LLMs.
- [ ] Implement `with_structured_output(T)` with direct deserialization into Crystal structs.
- [ ] Unit tests for tool invocation and JSON mapping.

### Phase 3: Text Splitters & RAG
- [ ] Define the `Document` structure (text, identifier, metadata `Hash(String, JSON::Any)`).
- [ ] Implement `CharacterTextSplitter` and `RecursiveCharacterTextSplitter`.
- [ ] Implement `MarkdownTextSplitter` (respect for headings and code blocks).
- [ ] Define the `BaseEmbeddings` interface and the `OpenAIEmbeddings` connector.
- [ ] Implement `InMemoryVectorStore` with cosine similarity search (`similarity_search(query, k)`).
- [ ] Implement `VectorStoreRetriever` convertible to an LCEL `Runnable`.

### Phase 4: Autonomous Agents & Orchestration
- [ ] Implement the agent state: `AgentState` (message history, context variables).
- [ ] Implement `ToolCallingAgent`: ReAct decision loop (LLM call → ToolCall resolution → Function calls → ToolMessage re-injection → Final response).
- [ ] Implement agent `Middlewares` (`Log` logging, `max_iterations` step limiting, guardrails).
- [ ] Implement an **MCP (Model Context Protocol)** client to dynamically load tools from MCP servers.
- [ ] Support for conversation memory (`ChatMessageHistory`, `WindowBufferMemory`).

### Phase 5: Stabilization, Documentation & Ecosystem
- [ ] Documentation generated via `crystal doc`.
- [ ] Series of step-by-step examples in `examples/`:
  - Interactive CLI with smooth streaming.
  - RAG pipeline indexing local Markdown files.
  - Autonomous agent connected to Ollama and local system tools.
- [ ] Continuous integration (GitHub Actions: `crystal spec`, `crystal tool format`).

---

## 7. Crystal-Specific Pitfalls & Golden Rules

1. **Avoid excessive polymorphism based on `Object` or overly broad `Union`**:
   - In Crystal, giant unions (e.g. `String | Int32 | Float64 | Array(Message) | ...`) hurt performance and obscure the code.
   - Use strict generic types (`Runnable(Input, Output)`) or dedicated structs.
2. **Allocation management in streaming flows**:
   - LLMs emit hundreds of micro-chunks over SSE. Avoid allocating multiple intermediate strings: use `String::Builder` or stream directly into an `IO`.
3. **Timeouts and Long HTTP Connections**:
   - LLM calls (particularly with large reasoning or slow local models) can take several dozen seconds.
   - Explicitly configure `read_timeout` and `connect_timeout` on `HTTP::Client` (e.g. 120 seconds by default).
4. **Macros: Clarity Before Magic**:
   - Do not overload the code with opaque macros. Prefer classic methods and classes; reserve macros for JSON Schema generation and declarative tool registration.
