# Detailed Implementation Plan — `langchain.cr`

> **Version**: 1.1 (technical review of 2026-10-23: LCEL fixes, batch, polymorphic serialization, HTTP pool, retry, tool-call streaming)
> **Author**: Raj Deenoo  
> **Target**: Crystal `>= 1.18.0`  
> **Status**: Reference document for step-by-step development 

> **Review note**: all code snippets in this document marked *"verified"* were compiled and run under Crystal 1.18.2. Sections §2.2, §2.3, §2.4, §2.5 and §2.1 incorporate the fixes from the review (LCEL typing aligned on `PromptValue`, `Proc`-based `LambdaRunnable` constructor, polymorphic `Message.parse` factory, bounded `batch` with error propagation, real HTTP pool, 429/5xx retry, merging of streamed tool-calls).

This document provides the exhaustive technical specifications, API signatures, file tree, and test matrix for implementing **`langchain.cr`**.

---

## Table of Contents

1. [General Architecture & File Tree](#1-general-architecture--file-tree)
2. [Technical Specifications of the Target Modules](#2-technical-specifications-of-the-target-modules)
   - [2.1 Message System & Metadata](#21-message-system--metadata)
   - [2.2 Typed LCEL: `Runnable(Input, Output)`](#22-typed-lcel-runnableinput-output)
   - [2.3 Prompts & Templates](#23-prompts--templates)
   - [2.4 Language Models & Streaming](#24-language-models--streaming)
   - [2.5 Provider Adapters](#25-provider-adapters)
   - [2.6 Tool DSL & JSON Schemas](#26-tool-dsl--json-schemas)
   - [2.7 Type-Safe Structured Output](#27-type-safe-structured-output)
   - [2.8 RAG Pipeline (Documents, Splitters, Embeddings, Stores)](#28-rag-pipeline-documents-splitters-embeddings-stores)
   - [2.9 Autonomous Agents & Middlewares](#29-autonomous-agents--middlewares)
   - [2.10 MCP Client (Model Context Protocol)](#210-mcp-client-model-context-protocol)
   - [2.11 Conversation Memory (Chat History)](#211-conversation-memory-chat-history)
3. [Implementation Roadmap (Sprints & Deliverables)](#3-implementation-roadmap-sprints--deliverables)
4. [Concurrency, Memory & Error Handling](#4-concurrency-memory--error-handling)
5. [Acceptance Matrix & Test Suites](#5-acceptance-matrix--test-suites)

---

## 1. General Architecture & File Tree

### 1.1 Namespaces and Breakdown

The project is organised around a root `LangChain` module (with an alias `Langchain = LangChain` for compliance with the shard name) subdivided into self-contained thematic submodules:

```
LangChain
├── Core
│   ├── Messages
│   ├── Prompts
│   ├── Runnables
│   ├── OutputParsers
│   └── Tools
├── Providers
│   ├── OpenAICompatible   # generic: also covers DeepSeek, Groq, OpenRouter, vLLM (change base_url)
│   ├── OpenAI
│   ├── Ollama
│   └── Anthropic
├── RAG
│   ├── TextSplitters
│   ├── Embeddings
│   ├── VectorStores
│   └── Retrievers
├── Agents
│   ├── Middlewares
│   └── Executors
├── Memory
└── MCP
```

> **0.1 scope decision**: there is **no** dedicated `OpenRouter` namespace — OpenRouter is an OpenAI-compatible endpoint, consumed via `OpenAICompatibleChatModel` with `base_url: "https://openrouter.ai/api/v1"`. `ParallelRunnable` and `RunnableFallback` (present in LangChain Python) are **deferred to post-0.1** to keep the initial API surface under control.

### 1.2 Complete Source Tree

```
langchain.cr/
├── shard.yml
├── README.md
├── LICENSE
├── migration.md
├── implementation.md
├── src/
│   ├── langchain.cr
│   └── langchain/
│       ├── version.cr
│       ├── errors.cr
│       ├── core/
│       │   ├── message_role.cr
│       │   ├── token_usage.cr
│       │   ├── tool_call.cr
│       │   ├── message.cr
│       │   ├── prompt_value.cr
│       │   ├── runnables/
│       │   │   ├── config.cr
│       │   │   ├── runnable.cr
│       │   │   ├── chain.cr
│       │   │   └── lambda.cr
│       │   ├── prompts/
│       │   │   ├── prompt_template.cr
│       │   │   ├── message_prompt_template.cr
│       │   │   └── chat_prompt_template.cr
│       │   ├── output_parsers/
│       │   │   ├── base_parser.cr
│       │   │   ├── string_parser.cr
│       │   │   ├── json_parser.cr
│       │   │   └── serializable_parser.cr
│       │   ├── language_models/
│       │   │   ├── base_chat_model.cr
│       │   │   └── chat_result.cr
│       │   ├── tools/
│       │   │   ├── base_tool.cr
│       │   │   ├── json_schema.cr
│       │   │   ├── typed_tool.cr
│       │   │   ├── tool_registry.cr
│       │   │   └── dsl.cr
│       │   └── documents/
│       │       └── document.cr
│       ├── providers/
│       │   ├── client_pool.cr
│       │   ├── sse_reader.cr
│       │   ├── openai_compatible/
│       │   │   ├── client.cr
│       │   │   └── chat_model.cr
│       │   ├── openai/
│       │   │   ├── chat_model.cr
│       │   │   └── embeddings.cr
│       │   ├── ollama/
│       │   │   ├── chat_model.cr
│       │   │   └── embeddings.cr
│       │   └── anthropic/
│       │       └── chat_model.cr
│       ├── rag/
│       │   ├── embeddings/
│       │   │   └── base_embeddings.cr
│       │   ├── text_splitters/
│       │   │   ├── base_splitter.cr
│       │   │   ├── character_splitter.cr
│       │   │   ├── recursive_splitter.cr
│       │   │   └── markdown_splitter.cr
│       │   ├── vector_stores/
│       │   │   ├── base_vector_store.cr
│       │   │   ├── in_memory_vector_store.cr
│       │   │   └── math_utils.cr
│       │   └── retrievers/
│       │       └── vector_retriever.cr
│       ├── agents/
│       │   ├── state.cr
│       │   ├── middleware.cr
│       │   ├── tool_calling_agent.cr
│       │   └── agent_executor.cr
│       ├── memory/
│       │   ├── base_chat_history.cr
│       │   ├── in_memory_chat_history.cr
│       │   └── window_buffer_memory.cr
│       └── mcp/
│           ├── types.cr
│           ├── client.cr
│           └── tool_adapter.cr
├── spec/
│   ├── spec_helper.cr
│   ├── core/
│   │   ├── messages_spec.cr
│   │   ├── prompts_spec.cr
│   │   ├── runnables_spec.cr
│   │   ├── parsers_spec.cr
│   │   └── tools_spec.cr
│   ├── providers/
│   │   ├── sse_reader_spec.cr
│   │   ├── openai_compatible_spec.cr
│   │   ├── openai_spec.cr
│   │   ├── ollama_spec.cr
│   │   └── anthropic_spec.cr
│   ├── rag/
│   │   ├── text_splitters_spec.cr
│   │   ├── math_utils_spec.cr
│   │   ├── in_memory_vector_store_spec.cr
│   │   └── vector_retriever_spec.cr
│   ├── agents/
│   │   ├── tool_calling_agent_spec.cr
│   │   └── middleware_spec.cr
│   ├── memory/
│   │   └── chat_history_spec.cr
│   └── mcp/
│       └── mcp_client_spec.cr
└── examples/
    ├── 01_simple_chat.cr
    ├── 02_streaming_chat.cr
    ├── 03_lcel_chain.cr
    ├── 04_structured_output.cr
    ├── 05_tool_calling_agent.cr
    ├── 06_local_ollama.cr
    ├── 07_rag_in_memory.cr
    └── 08_mcp_agent.cr
```

---

## 2. Technical Specifications of the Target Modules

### 2.1 Message System & Metadata

#### File: `src/langchain/core/message_role.cr`
```crystal
module LangChain::Core
  enum MessageRole
    System
    User
    Assistant
    Tool

    def to_s : String
      super.downcase
    end
  end
end
```

#### File: `src/langchain/core/token_usage.cr`
```crystal
module LangChain::Core
  struct TokenUsage
    include JSON::Serializable

    getter prompt_tokens : Int32
    getter completion_tokens : Int32
    getter total_tokens : Int32

    def initialize(@prompt_tokens : Int32 = 0, @completion_tokens : Int32 = 0, @total_tokens : Int32 = 0)
    end
  end
end
```

#### File: `src/langchain/core/tool_call.cr`
```crystal
module LangChain::Core
  struct ToolCall
    include JSON::Serializable

    getter id : String
    getter type : String = "function"
    getter function : FunctionCall

    struct FunctionCall
      include JSON::Serializable
      getter name : String
      getter arguments : String

      def initialize(@name : String, @arguments : String)
      end
    end

    def initialize(@id : String, @function : FunctionCall, @type : String = "function")
    end

    def initialize(id : String, name : String, arguments : String)
      @id = id
      @function = FunctionCall.new(name, arguments)
    end
  end

  struct ToolCallChunk
    getter index : Int32
    getter id : String?
    getter name : String?
    getter arguments_delta : String?

    def initialize(@index : Int32, @id : String? = nil, @name : String? = nil, @arguments_delta : String? = nil)
    end
  end
end
```

#### File: `src/langchain/core/message.cr`
> **Verified** (compilation + JSON round-trip under Crystal 1.18.2). Polymorphic deserialization goes through the `Message.parse` factory: the constructor generated by `JSON::Serializable` cannot instantiate an abstract `struct`.
```crystal
module LangChain::Core
  abstract struct Message
    include JSON::Serializable

    getter role : MessageRole
    getter content : String

    def initialize(@role : MessageRole, @content : String)
    end

    # Polymorphic factory: dispatches to the subtype based on the "role" field.
    # Named `parse` so as not to shadow the precisely typed `from_json`
    # (returning `self`) that JSON::Serializable generates for each subtype.
    def self.parse(json : String) : Message
      from_pull(JSON::PullParser.new(json))
    end

    # Makes `Array(Message).from_json` functional (redefines the constructor
    # via the pull-parser, which would otherwise try to allocate the abstract struct).
    def self.new(pull : JSON::PullParser) : Message
      from_pull(pull)
    end

    private def self.from_pull(pull : JSON::PullParser) : Message
      raw = pull.read_raw
      role = JSON.parse(raw)["role"].as_s
      case role
      when "system"    then SystemMessage.from_json(raw)
      when "user"      then HumanMessage.from_json(raw)
      when "assistant" then AIMessage.from_json(raw)
      when "tool"      then ToolMessage.from_json(raw)
      else                  raise ArgumentError.new("Unknown message role: #{role}")
      end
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

  struct AIMessage < Message
    getter tool_calls : Array(ToolCall)?
    getter usage : TokenUsage?

    def initialize(content : String, @tool_calls : Array(ToolCall)? = nil, @usage : TokenUsage? = nil)
      super(MessageRole::Assistant, content)
    end

    def has_tool_calls? : Bool
      !@tool_calls.nil? && !@tool_calls.not_nil!.empty?
    end
  end

  struct AIMessageChunk
    getter delta_content : String
    getter tool_call_chunks : Array(ToolCallChunk)?

    def initialize(@delta_content : String, @tool_call_chunks : Array(ToolCallChunk)? = nil)
    end

    # Merge of two chunks (standard aggregation on the streaming consumer side).
    def +(other : AIMessageChunk) : AIMessageChunk
      merged_tools = if a = @tool_call_chunks
                       if b = other.tool_call_chunks
                         a + b
                       else
                         a
                       end
                     else
                       other.tool_call_chunks
                     end
      AIMessageChunk.new(@delta_content + other.delta_content, merged_tools)
    end
  end

  struct ToolMessage < Message
    getter tool_call_id : String
    getter name : String?

    def initialize(content : String, @tool_call_id : String, @name : String? = nil)
      super(MessageRole::Tool, content)
    end
  end
end
```

**Usage notes (from the review)**:
- **Reading back a persisted conversation**: `Message.parse(json)` (single message) or `Array(Message).from_json(json)` (complete conversation) — the latter only works thanks to the redefinition of `self.new(pull)`. After `parse`, the static type is `Message`: downcast via `.as(AIMessage)` to access `tool_calls`.
- **Serialization**: nullable fields (`tool_calls`, `usage`, `name`) are omitted from the JSON when `nil` — payload directly compatible with the OpenAI API.
- **Typing pitfall**: a literal `[HumanMessage.new("x")]` is typed `Array(HumanMessage)`, which is **not** an `Array(Message)` (invariant generics). Annotate literals (`[msg] of Message`) or build via `to_messages`, which already casts `.as(Message)`.

---

### 2.2 Typed LCEL: `Runnable(Input, Output)`

In Crystal, the pipe operator `|` is overloaded in `Runnable(Input, Output)` to compose typed pipelines verified at compile time.

> **Golden rule (review)**: for `prompt | model | parser` to compile, **template outputs are `PromptValue`** (abstract type, cf. §2.3) and **model inputs are `PromptValue`** (cf. §2.4). The other links (`parsers`, `retrievers`, lambdas) type their ends freely, but every template→model junction goes through `PromptValue`. Since Crystal generics are invariant, a union (`Array(Message) | PromptValue`) or a precise subtype (`StringPromptValue`) in place of the contract **breaks pipe compilation** — this is the flaw corrected by this version of the plan.

> **Composed streaming (addition)**: `Runnable#stream(input, &block : Output ->)` —
> public API with a CAPTURED block, delegated to the extension point
> `stream_into(input, config, sink : Proc(Output, Nil))` (universal single-emission
> fallback); `Chain#stream_into` negotiates a delta fast-path via
> predicates (`chunk_producer?` / `chunk_consumer?` — NB: `responds_to?` does not
> narrow a module type) wired by channel (`stream_chunks_channel`
> producer / `consume_channel` → `consume_into` consumer).
> `(prompt | model | StringOutputParser).stream` delivers tokens as they
> come; any other composition degrades gracefully. `Proc` sinks
> (rather than `yield` blocks, which are always inlined) make it possible to stream a
> homogeneous chain (`lambda(String, String) | lambda(String, String)`);
> counterpart: `break` is forbidden in the LCEL `stream` block.
>
> **Compiler workaround (Crystal 1.18)**: `Chain` never dispatches
> via ivars typed by the module (`@first : Runnable(I, M)`).
> The virtual type of such an ivar is frozen on the implementations
> known at first typing: if a class hierarchy (parsers,
> models) includes `Runnable(I, O)`, a generic class instantiated afterwards
> (`LambdaRunnable(I, O)`, `Chain`) is dispatched as a member of the
> hierarchy — `model | parser` then `model | lambda(AIMessage, String)`:
> the second `invoke` returned the parser's result (or segfaulted).
> `initialize`, instantiated with the CONCRETE types of the links, captures
> their operations in typed `Proc`s.
>
> **Callbacks (addition)**: `RunnableConfig(callbacks:)` + `RunnableEvent`
> (Start/End/Error, tags/metadata, `inspect` reprs) — per-STAGE instrumentation in `Chain#invoke`: nested chains produce the full
> span tree without touching the models. Ready-to-use `Tracer`. Out of v1:
> Token events, correlation under concurrent `batch`.

#### File: `src/langchain/core/runnables/config.cr`
```crystal
module LangChain::Core
  struct RunnableConfig
    getter tags : Array(String)                  # consumed by agent middlewares (tracing)
    getter metadata : Hash(String, String)       # consumed by agent middlewares (tracing)
    getter max_concurrency : Int32?              # applied by Runnable#batch (fiber bound)
    getter timeout : Time::Span?                 # applied by providers (select around the network call)

    def initialize(
      @tags : Array(String) = [] of String,
      @metadata : Hash(String, String) = {} of String => String,
      @max_concurrency : Int32? = nil,
      @timeout : Time::Span? = nil
    )
    end
  end
end
```
> **Review**: in v1.0, these fields were declared but never consumed. v1.1 wires them up — `max_concurrency` is used by `batch` (§2.2), `timeout`/`tags`/`metadata` are specified in §4.1.

#### File: `src/langchain/core/runnables/runnable.cr`
> **Verified** (compilation + tests of ordering, bounded concurrency and error propagation under Crystal 1.18.2).
```crystal
module LangChain::Core
  module Runnable(Input, Output)
    abstract def invoke(input : Input, config : RunnableConfig? = nil) : Output

    DEFAULT_BATCH_CONCURRENCY = 5

    # Parallel execution via Crystal Fibers, with BOUNDED concurrency.
    # Error policy: all inputs are executed; if at least one
    # fails, the first exception (by increasing index) is raised at the end.
    def batch(inputs : Enumerable(Input), config : RunnableConfig? = nil) : Array(Output)
      limit = config.try(&.max_concurrency) || DEFAULT_BATCH_CONCURRENCY
      permits = Channel(Nil).new(limit)
      limit.times { permits.send(nil) }

      items = inputs.to_a
      channel = Channel(Tuple(Int32, Output | Exception)).new

      items.each_with_index do |item, idx|
        permits.receive # waits for a token: concurrency never exceeds `limit`
        spawn do
          value : Output | Exception = begin
            invoke(item, config)
          rescue ex : Exception
            ex # propagated to the caller via the channel, without killing the fiber
          end
          # NB: release the token BEFORE sending the result. Otherwise, as soon as
          # items.size > limit, main blocks on permits.receive while
          # the fiber blocks on channel.send (unbuffered channel) — circular
          # wait. Deadlock observed by the `bounds concurrency` spec
          # during Sprint 0 and fixed since.
          permits.send(nil)
          channel.send({idx, value})
        end
      end

      slots = Array(Output | Exception | Nil).new(items.size, nil)
      items.size.times do
        idx, value = channel.receive
        slots[idx] = value
      end

      slots.map do |slot|
        value = slot.not_nil!
        raise value.as(Exception) if value.is_a?(Exception)
        value.as(Output)
      end
    end

    # Overload of the pipe operator `|`
    def |(other : Runnable(Output, NextOutput)) forall NextOutput
      Chain(Input, Output, NextOutput).new(self, other)
    end
  end
end
```

#### File: `src/langchain/core/runnables/chain.cr`
```crystal
module LangChain::Core
  class Chain(Input, Middle, Output)
    include Runnable(Input, Output)

    # Current implementation: links captured as typed `Proc`s in
    # `initialize` (compiler workaround, cf. above) — sketch:
    @first_invoke : Proc(Input, RunnableConfig?, Middle)
    @second_invoke : Proc(Middle, RunnableConfig?, Output)

    def initialize(first : Runnable(Input, Middle), second : Runnable(Middle, Output))
      @first_invoke = Proc(Input, RunnableConfig?, Middle).new { |i, c| first.invoke(i, c).as(Middle) }
      @second_invoke = Proc(Middle, RunnableConfig?, Output).new { |i, c| second.invoke(i, c).as(Output) }
    end

    def invoke(input : Input, config : RunnableConfig? = nil) : Output
      @second_invoke.call(@first_invoke.call(input, config), config)
    end
  end
end
```

#### File: `src/langchain/core/runnables/lambda.cr`
> **Verified**. The initial pattern (block captured in `initialize` + convenience `self.new` with a different block arity) **does not compile** (`wrong number of block parameters`): we go through a positional `Proc`.
```crystal
module LangChain::Core
  class LambdaRunnable(Input, Output)
    include Runnable(Input, Output)

    # Positional Proc (not a captured block) to allow the convenience
    # constructor below without a block-arity conflict.
    def initialize(@proc : Proc(Input, RunnableConfig?, Output))
    end

    # Ergonomic variant: ignores the config.
    def self.new(&block : Input -> Output)
      new(Proc(Input, RunnableConfig?, Output).new { |input, _config| block.call(input) })
    end

    def invoke(input : Input, config : RunnableConfig? = nil) : Output
      @proc.call(input, config)
    end
  end
end
```

---

### 2.3 Prompts & Templates

#### File: `src/langchain/core/prompt_value.cr`
```crystal
module LangChain::Core
  abstract struct PromptValue
    abstract def to_string : String
    abstract def to_messages : Array(Message)
  end

  struct StringPromptValue < PromptValue
    getter text : String

    def initialize(@text : String)
    end

    def to_string : String
      @text
    end

    def to_messages : Array(Message)
      [HumanMessage.new(@text).as(Message)]
    end
  end

  struct ChatPromptValue < PromptValue
    getter messages : Array(Message)

    def initialize(@messages : Array(Message))
    end

    def to_string : String
      @messages.map { |m| "#{m.role}: #{m.content}" }.join("\n")
    end

    def to_messages : Array(Message)
      @messages
    end
  end
end
```

#### File: `src/langchain/core/prompts/prompt_template.cr`
> **Verified**. Two review fixes:
> 1. **`Output` = `PromptValue`** (the abstract type) rather than `StringPromptValue` — since Crystal generics are invariant, `prompt | model` would not compile if the model expected precisely `StringPromptValue`. The covariant `StringPromptValue` return of `invoke` remains allowed.
> 2. **Single-pass substitution** — sequential per-variable `gsub`s allowed injection (`{"a" => "{b}"}` re-substituted with the value of `b`). The block form also neutralises interpretation of `\1` sequences.
>
> **Updated (2026-11 review)**: the single pass also recognises `{{` / `}}` escapes (literal braces, like Python f-strings) via `TOKEN_PATTERN = /\{\{|\}\}|\{([a-zA-Z0-9_]+)\}/` — `{{var}}` is the text `{var}`, not a variable.
```crystal
module LangChain::Core
  class PromptTemplate
    include Runnable(Hash(String, String), PromptValue)

    VAR_PATTERN = /\{([a-zA-Z0-9_]+)\}/

    getter template : String
    getter input_variables : Set(String)

    def initialize(@template : String)
      @input_variables = extract_variables(@template)
    end

    def self.from_template(template : String) : self
      new(template)
    end

    def format(values : Hash(String, String)) : String
      validate_inputs!(values)
      # Single pass: a value containing "{other_var}" is NOT re-substituted,
      # and an unknown variable stays literal.
      @template.gsub(VAR_PATTERN) do
        values.fetch($~[1], $~[0])
      end
    end

    def invoke(input : Hash(String, String), config : RunnableConfig? = nil) : StringPromptValue
      StringPromptValue.new(format(input))
    end

    private def extract_variables(text : String) : Set(String)
      vars = Set(String).new
      text.scan(VAR_PATTERN) do |match|
        vars << match[1]
      end
      vars
    end

    private def validate_inputs!(values : Hash(String, String))
      missing = @input_variables - values.keys.to_set
      unless missing.empty?
        raise ArgumentError.new("Missing prompt variables: #{missing.join(", ")}")
      end
    end
  end
end
```

#### File: `src/langchain/core/prompts/chat_prompt_template.cr`
> **Verified** (same typing fix as `PromptTemplate`: `Output` = `PromptValue`). The `Tool` role now raises explicitly instead of being silently rendered as a `HumanMessage`.
>
> **Updated (2026-11 review)**: inputs are `Array(MessageTemplate | MessagesPlaceholder)` (`entries` getter; `message_templates` is its filtered view). A `MessagesPlaceholder("history", optional:)` inserts a list of messages, provided to `format_messages(values, {"history" => msgs})` or bound via `with_messages(name) { ... }` / `with_history(name, memory)` (re-read on each render — the LCEL input remains `Hash(String, String)`). Templates are precompiled at construction.
```crystal
module LangChain::Core
  class ChatPromptTemplate
    include Runnable(Hash(String, String), PromptValue)

    alias MessageTemplate = Tuple(MessageRole, String)

    getter message_templates : Array(MessageTemplate)

    def initialize(@message_templates : Array(MessageTemplate))
    end

    def self.from_messages(templates : Array(Tuple(MessageRole, String))) : self
      new(templates)
    end

    def invoke(input : Hash(String, String), config : RunnableConfig? = nil) : ChatPromptValue
      messages = @message_templates.map do |role, tmpl|
        pt = PromptTemplate.new(tmpl)
        rendered = pt.format(input)
        case role
        when MessageRole::System    then SystemMessage.new(rendered).as(Message)
        when MessageRole::User      then HumanMessage.new(rendered).as(Message)
        when MessageRole::Assistant then AIMessage.new(rendered).as(Message)
        when MessageRole::Tool
          raise ArgumentError.new(
            "The Tool role is not a template: add ToolMessages directly to the messages"
          )
        else
          HumanMessage.new(rendered).as(Message)
        end
      end
      ChatPromptValue.new(messages)
    end
  end
end
```

---

### 2.4 Language Models & Streaming

#### File: `src/langchain/core/language_models/base_chat_model.cr`
> **Verified** (major review fix). The model's LCEL contract is `Runnable(PromptValue, AIMessage)`: `Input` = `PromptValue` (the abstract type), **not** `Array(Message)` nor a union.
>
> **Why**: Crystal generics are invariant. If the model exposed `Runnable(Array(Message), AIMessage)` with a mere `invoke(PromptValue)` overload, `PromptTemplate`'s `|` operator (which requires `Runnable(StringPromptValue, ...)`) would reject the model — **`prompt | model` would not compile**, as observed at compile time with the initial design. With `Input = PromptValue`:
> - `prompt | model | parser` compiles (templates produce subtypes of `PromptValue`, admitted by covariance of the return type);
> - `model.invoke([...] of Message)` remains available via a convenience overload, outside the LCEL contract.
```crystal
module LangChain::Core
  abstract class BaseChatModel
    include Runnable(PromptValue, AIMessage)

    # The LCEL contract: the input is a PromptValue (String or Chat)
    abstract def invoke(input : PromptValue, config : RunnableConfig? = nil) : AIMessage

    # Convenience (outside the LCEL contract): directly accepts a list of messages.
    def invoke(input : Array(Message), config : RunnableConfig? = nil) : AIMessage
      invoke(ChatPromptValue.new(input).as(PromptValue), config)
    end

    # Block streaming (iterator with yield). `config.timeout` applies
    # to the stream; the final AIMessage carries `usage` if the provider reports it.
    abstract def stream(messages : Array(Message), config : RunnableConfig? = nil,
                        &block : AIMessageChunk ->) : AIMessage

    # Streaming via a Crystal Channel (CSP). `ChunkChannel` (subclass of
    # `Channel(AIMessageChunk)`) carries the producer's error: emitted fragments
    # are delivered, then `receive?` RE-RAISES the original exception at the end
    # of the stream (never swallowed, never re-raised in the fiber). Same transport
    # for the delta protocol of `Chain#stream`.
    def stream_channel(messages : Array(Message),
                       config : RunnableConfig? = nil) : Channel(AIMessageChunk)
      channel = ChunkChannel.new(STREAM_CHANNEL_BUFFER)
      spawn do
        begin
          stream(messages, config) { |chunk| channel.send(chunk) }
          channel.close
        rescue Channel::ClosedError
          # consumer gone
        rescue ex
          channel.fail(ex)
        end
      end
      channel
    end

    # Tool binding — `tool_choice` controls the calling policy
    # (nil = API default, cf. Core::ToolChoice: auto/none/required/tool).
    abstract def bind_tools(tools : Array(Tool), tool_choice : ToolChoice? = nil) : BaseChatModel

    # Output format constraint (json_object / json_schema, cf.
    # Core::ResponseFormat) — concrete: models without support raise
    # NotImplementedError (no breakage for custom implementers).
    def with_response_format(format : ResponseFormat) : BaseChatModel
      raise NotImplementedError.new(
        "#{self.class} does not support response_format (with_response_format)")
    end
  end
end
```

---

### 2.5 Provider Adapters

#### File: `src/langchain/providers/client_pool.cr`
> **Verified** (concurrent borrows and replacement of failed connections tested). Real pool of persistent connections (`keep-alive`): a bounded channel of clients, one borrow per fiber via `with_client`, connection replacement if a request fails. The initial version (factory creating a client **per request**) contradicted the "keep-alive" promise — each call would have reopened a TCP/TLS connection.
```crystal
module LangChain::Providers
  class ClientPool
    getter base_url : URI

    def initialize(@base_url : URI, @pool_size : Int32 = 8, @timeout : Time::Span = 120.seconds)
      @idle = Channel(HTTP::Client).new(@pool_size)
      @pool_size.times { @idle.send(build_client) }
    end

    # Borrows a client (blocks if the pool is exhausted), runs the block,
    # returns the client to the pool. On exception, the connection —
    # potentially corrupted — is closed and replaced.
    def with_client(&block : HTTP::Client -> T) forall T
      client = @idle.receive
      begin
        result = block.call(client)
        @idle.send(client) # returns the connection to the pool
        result
      rescue ex
        client.close
        @idle.send(build_client)
        raise ex
      end
    end

    private def build_client : HTTP::Client
      client = HTTP::Client.new(@base_url)
      client.connect_timeout = 15.seconds
      client.read_timeout = @timeout
      client
    end
  end
end
```
> **Note**: an `HTTP::Client` is not safe for concurrent multi-fiber use — hence exclusive borrowing via `with_client` rather than simple sharing.

#### File: `src/langchain/providers/sse_reader.cr`
Standalone component for parsing SSE streams (`text/event-stream`) for OpenAI, Ollama and Groq:
```crystal
module LangChain::Providers
  module SSEReader
    def self.each_event(io : IO, &block : String ->)
      io.each_line do |line|
        line = line.strip
        next if line.empty?
        if line.starts_with?("data: ")
          payload = line[6..-1]
          next if payload == "[DONE]"
          yield payload
        end
      end
    end
  end
end
```

#### File: `src/langchain/providers/openai_compatible/chat_model.cr`
> **Verified in integration** (compilation of the full model + `prompt \| model \| parser` + `serialize_message`/`parse_chat_response` on a real OpenAI payload, under Crystal 1.18.2; tool-call accumulator, `handle_errors!` and `with_retries` tested in isolation). Generic adapter reusable for OpenAI, DeepSeek, Groq, OpenRouter, vLLM and Ollama v1 (`/v1/chat/completions`).
```crystal
module LangChain::Providers
  class OpenAICompatibleChatModel < Core::BaseChatModel
    RETRYABLE_STATUSES = {429, 500, 502, 503, 504}

    property api_key : String
    property base_url : String
    property model : String
    property temperature : Float64? # sent only if set (reasoning models)
    property max_tokens : Int32?
    property top_p : Float64?
    property stop : Array(String)?
    property max_retries : Int32 = 3 # RETRY attempts: 3 → at most 4 requests
    property bound_tools : Array(Core::Tool)?

    def initialize(
      @model : String,
      @api_key : String = ENV.fetch("OPENAI_API_KEY", ""),
      @base_url : String = "https://api.openai.com/v1",
      @temperature : Float64? = nil,
      @max_tokens : Int32? = nil,
      @top_p : Float64? = nil,
      @stop : Array(String)? = nil
    )
      @pool = ClientPool.new(URI.parse(@base_url))
    end

    def bind_tools(tools : Array(Core::Tool), tool_choice : Core::ToolChoice? = nil) : Core::BaseChatModel
      clone_model = self.dup
      clone_model.bound_tools = tools
      clone_model.tool_choice = tool_choice
      clone_model
    end

    # --- LCEL contract (cf. §2.4) ---
    def invoke(input : Core::PromptValue, config : Core::RunnableConfig? = nil) : Core::AIMessage
      payload = build_payload(input.to_messages, stream: false)
      response = @pool.with_client do |client|
        with_retries do
          client.post("/chat/completions", headers: default_headers, body: payload.to_json)
        end
      end
      handle_errors!(response)
      parse_chat_response(response.body)
    end

    # --- Streaming: text AND tool_calls (merged by index) ---
    # (current implementation: `config` timeout, `StreamErrors` on
    # `{"error": ...}` payloads, usage via `stream_options.include_usage`)
    def stream(messages : Array(Core::Message), config : Core::RunnableConfig? = nil,
               &block : Core::AIMessageChunk ->) : Core::AIMessage
      payload = build_payload(messages, stream: true)
      full_content = String::Builder.new
      tool_ids = Hash(Int32, String).new
      tool_names = Hash(Int32, String).new
      tool_args = Hash(Int32, String::Builder).new

      @pool.with_client do |client|
        client.post("/chat/completions", headers: default_headers, body: payload.to_json) do |response|
          handle_errors!(response)
          SSEReader.each_event(response.body_io) do |event_json|
            event = JSON.parse(event_json)
            delta = event["choices"]?.try(&.[0]?).try(&.["delta"]?)
            next unless delta

            # Text fragments
            if text = delta["content"]?.try(&.as_s?)
              unless text.empty?
                full_content << text
                yield Core::AIMessageChunk.new(text)
              end
            end

            # Tool-call fragments: id and name arrive on the first
            # fragment, arguments are concatenated fragment by fragment.
            if tcs = delta["tool_calls"]?.try(&.as_a?)
              chunks = Array(Core::ToolCallChunk).new
              tcs.each do |tc|
                index = tc["index"].as_i
                if id = tc["id"]?.try(&.as_s?)
                  tool_ids[index] = id
                end
                if fn = tc["function"]?
                  if name = fn["name"]?.try(&.as_s?)
                    tool_names[index] = name
                  end
                  if args = fn["arguments"]?.try(&.as_s?)
                    (tool_args[index] ||= String::Builder.new) << args
                  end
                end
                chunks << Core::ToolCallChunk.new(
                  index: index,
                  id: tool_ids[index]?,
                  name: tool_names[index]?,
                  arguments_delta: tc["function"]?.try(&.["arguments"]?).try(&.as_s?)
                )
              end
              yield Core::AIMessageChunk.new("", chunks) unless chunks.empty?
            end
          end
        end
      end

      tool_calls = tool_ids.keys.sort.map { |i| Core::ToolCall.new(tool_ids[i], tool_names[i], tool_args[i].to_s) }
      Core::AIMessage.new(full_content.to_s, tool_calls.empty? ? nil : tool_calls)
    end

    # --- Errors & retries ---
    private def handle_errors!(response : HTTP::Client::Response) : Nil
      return if response.status.success?
      case response.status_code
      when 401, 403 then raise Errors::AuthenticationError.new(response.status_code, response.body)
      when 429      then raise Errors::RateLimitError.new(response.status_code, response.body)
      else               raise Errors::APIError.new(response.status_code, response.body)
      end
    end

    # Exponential backoff + jitter; honours the Retry-After header (429),
    # capped at `max_retry_delay` (30 s). After `max_retries` RETRY
    # attempts, `handle_errors!` raises the typed error.
    private def with_retries(&block : -> HTTP::Client::Response) : HTTP::Client::Response
      attempt = 0
      base_delay = 0.5_f64
      loop do
        response = block.call
        return response unless RETRYABLE_STATUSES.includes?(response.status_code)
        attempt += 1
        handle_errors!(response) if attempt > @max_retries
        retry_after = response.headers["Retry-After"]?.try(&.to_f?)
        delay = retry_after || base_delay * (2 ** (attempt - 1)) + rand(0.0..0.25)
        sleep({delay.seconds, 30.seconds}.min)
      end
    end

    private def default_headers : HTTP::Headers
      HTTP::Headers{
        "Authorization" => "Bearer #{@api_key}",
        "Content-Type"  => "application/json",
      }
    end

    private def build_payload(messages : Array(Core::Message), stream : Bool) : Hash(String, JSON::Any)
      payload = Hash(String, JSON::Any).new
      payload["model"] = JSON::Any.new(@model)
      payload["stream"] = JSON::Any.new(stream)
      payload["messages"] = JSON::Any.new(messages.map { |m| serialize_message(m) })
      if temperature = @temperature
        payload["temperature"] = JSON::Any.new(temperature)
      end
      # Guard via a local variable: `... if @ivar` alone does not narrow the
      # nullable type in the expression (observed at compile time during the review).
      if max_tokens = @max_tokens
        # `max_tokens_key`: "max_tokens" (compatible models) or
        # "max_completion_tokens" (OpenAIChatModel)
        payload[max_tokens_key] = JSON::Any.new(max_tokens)
      end
      if top_p = @top_p
        payload["top_p"] = JSON::Any.new(top_p)
      end
      if stop = @stop
        payload["stop"] = JSON::Any.new(stop.map { |s| JSON::Any.new(s) })
      end
      if tools = @bound_tools
        payload["tools"] = JSON::Any.new(tools.map { |t| JSON.parse(t.to_openai_schema.to_json) })
      end
      payload
    end

    # Serializes a Message to the OpenAI format (dispatch on the dynamic type).
    private def serialize_message(message : Core::Message) : JSON::Any
      base = {
        "role"    => JSON::Any.new(message.role.to_s),
        "content" => JSON::Any.new(message.content),
      }
      case message
      when Core::AIMessage
        if message.has_tool_calls?
          base["tool_calls"] = JSON::Any.new(
            message.tool_calls.not_nil!.map { |tc| JSON.parse(tc.to_json) }
          )
        end
      when Core::ToolMessage
        base["tool_call_id"] = JSON::Any.new(message.tool_call_id)
      end
      JSON::Any.new(base)
    end

    private def parse_chat_response(body : String) : Core::AIMessage
      data = JSON.parse(body)
      message = data["choices"][0]["message"]
      content = message["content"]?.try(&.as_s?) || ""
      tool_calls = message["tool_calls"]?.try(&.as_a?).try &.map do |tc|
        Core::ToolCall.new(
          id: tc["id"].as_s,
          name: tc["function"]["name"].as_s,
          arguments: tc["function"]["arguments"].as_s
        )
      end
      usage = data["usage"]?.try do |u|
        Core::TokenUsage.new(
          prompt_tokens: u["prompt_tokens"].as_i,
          completion_tokens: u["completion_tokens"].as_i,
          total_tokens: u["total_tokens"].as_i
        )
      end
      Core::AIMessage.new(content, tool_calls, usage)
    end
  end
end
```
> **Notes**:
> - `JSON.parse(tc.to_json)` avoids hand-writing the `ToolCall` → `JSON::Any` conversion; if the cost of this double pass becomes measurable, a manual construction will replace this trick.
> - The `invoke(Array(Message))` overload of `BaseChatModel` (§2.4) covers the direct call `model.invoke([...] of Message)`.
> - OpenRouter : `OpenAICompatibleChatModel.new("anthropic/claude-…", base_url: "https://openrouter.ai/api/v1", api_key: ENV["OPENROUTER_API_KEY"])`.

---

### 2.6 Tool DSL & JSON Schemas

#### File: `src/langchain/core/tools/base_tool.cr`
```crystal
module LangChain::Core
  abstract class Tool
    abstract def name : String
    abstract def description : String
    abstract def parameters_schema : JSON::Any
    abstract def call(args_json : String) : String

    def to_openai_schema : Hash(String, JSON::Any)
      {
        "type" => JSON::Any.new("function"),
        "function" => JSON::Any.new({
          "name" => JSON::Any.new(name),
          "description" => JSON::Any.new(description),
          "parameters" => parameters_schema
        })
      }
    end
  end
end
```

#### File: `src/langchain/core/tools/tool_registry.cr`
> *(Version 1.0 of the plan presented this content under the `dsl.cr` file; `tool_registry.cr` is the right location. The `dsl.cr` file, delivered in Sprint 2, will provide macros automatically generating the skeleton below — name, description, schema and serializable `Args`.)*
```crystal
module LangChain::Core
  class ToolRegistry
    getter tools = Hash(String, Tool).new

    def register(tool : Tool)
      @tools[tool.name] = tool
    end

    def [](name : String) : Tool
      @tools[name]
    end

    def has_tool?(name : String) : Bool
      @tools.has_key?(name)
    end

    def execute(name : String, arguments_json : String) : String
      tool = @tools[name]? || raise Errors::ToolNotFoundError.new("Tool not found: #{name}")
      tool.call(arguments_json)
    end
  end
end
```

Example of use:
```crystal
class CalculatorTool < LangChain::Core::Tool
  def name : String
    "calculator"
  end

  def description : String
    "Performs a simple mathematical operation (addition, subtraction, multiplication, division)."
  end

  def parameters_schema : JSON::Any
    JSON.parse(%({
      "type": "object",
      "properties": {
        "expression": {"type": "string", "description": "The expression to evaluate, e.g. 2 + 2"}
      },
      "required": ["expression"]
    }))
  end

  struct Args
    include JSON::Serializable
    getter expression : String
  end

  def call(args_json : String) : String
    args = Args.from_json(args_json)
    # Safe computation
    "42"
  end
end
```

---

### 2.7 Type-Safe Structured Output

Makes it possible to extract strongly typed domain objects by exploiting `T.from_json`:
> **Adjusted during the review**: `Input` = `PromptValue` (composable after any template via `|`), the unused `@target_type` ivar is removed, and `sanitize_json` handles Markdown fences without a `json` tag as well as JSON embedded in text.

```crystal
module LangChain::Core
  class StructuredOutputRunnable(T)
    include Runnable(PromptValue, T)

    def initialize(@model : BaseChatModel)
    end

    def invoke(input : PromptValue, config : RunnableConfig? = nil) : T
      prompt_system = SystemMessage.new(
        "You must reply STRICTLY with a compliant JSON object without any Markdown formatting."
      )
      all_messages = ([prompt_system.as(Message)] + input.to_messages)
      ai_response = @model.invoke(ChatPromptValue.new(all_messages).as(PromptValue), config)

      T.from_json(sanitize_json(ai_response.content))
    end

    private def sanitize_json(raw : String) : String
      cleaned = raw.strip
      # Markdown fences ```json ... ``` or ``` ... ```
      if cleaned.starts_with?("```")
        cleaned = cleaned.sub(/^```[a-zA-Z]*\s*/, "").sub(/```\s*$/, "")
      end
      # JSON embedded in text: isolate the first complete object.
      if (start = cleaned.index('{')) && (finish = cleaned.rindex('}')) && start < finish
        cleaned = cleaned[start..finish]
      end
      cleaned
    end
  end
end
```

> **Updated (2026-11 review)**: sanitisation lives in `Core::JsonSanitizer` (shared with `JsonOutputParser`) and keeps the FIRST opened structure (`{` or `[`) — an array of objects `[{...}, {...}]` is no longer truncated to `{...},{...}`. In native mode, the initial messages are a copy (`to_messages.dup`): the repair loop no longer mutates the caller's prompt.
> **Done**: `StructuredOutputRunnable(T).new(model, native: true)` delegates
> the constraint to the API via `with_response_format(ResponseFormat.for(T))`
> (OpenAI `json_schema`, Anthropic `output_config`) — system prompt
> kept as the default mode. T must include `WithJsonSchema` (compile-time
> guard on `native`).
>
> **Done (continued)**: the generator directly produces the strict format
> (`json_schema(strict: true)`) — all required fields, nullable fields and fields
> with defaults as a `type: [T, "null"]` union (faithful to the capabilities of
> `from_json`: `nil` / default preserved), `additionalProperties: false`.
> `JsonSchemaStrictifier` remains for raw schemas (idempotent on already
> strict schemas).
>
> **Done (strict tools)**: `Tool#strict?` (per-tool flag) —
> `TypedTool` then generates the strict schema; OpenAI serializes
> `function.strict` with unions (Structured Outputs), Anthropic
> `tools[].strict` with the "omission" form produced by
> `JsonSchemaStrictifier.omission_form` (partial required, no unions —
> form of the official strict tool use examples).
>
> **Done (repair)**: `StructuredOutputRunnable(T).new(model,
> repair_attempts: 2)` — on parsing failure, the faulty response and
> the error are fed back to the model (OutputFixingParser pattern);
> on exhaustion, `OutputParserError` carrying the cause. `0` disables it.

---

### 2.8 RAG Pipeline (Documents, Splitters, Embeddings, Stores)

> **Done (filters)**: `MetadataFilter = Hash(String, JSON::Any)` (AND
> of structural equality) — `similarity_search(query, k, filter:)` as
> PRE-filtering (returns `[]` without an embedding call if no candidate),
> top-k among the filtered; `as_retriever(k:, filter:)` propagates the filter
> into LCEL chains.

#### File: `src/langchain/core/documents/document.cr`
```crystal
module LangChain::Core
  struct Document
    include JSON::Serializable

    getter id : String?
    getter page_content : String
    getter metadata : Hash(String, JSON::Any)

    def initialize(@page_content : String, @metadata : Hash(String, JSON::Any) = Hash(String, JSON::Any).new, @id : String? = nil)
    end
  end
end
```

#### File: `src/langchain/rag/text_splitters/recursive_splitter.cr`
Port of LangChain's `RecursiveCharacterTextSplitter`:
```crystal
module LangChain::RAG
  class RecursiveCharacterTextSplitter
    property chunk_size : Int32
    property chunk_overlap : Int32
    property separators : Array(String)

    def initialize(
      @chunk_size : Int32 = 1000,
      @chunk_overlap : Int32 = 200,
      @separators : Array(String) = ["\n\n", "\n", " ", ""]
    )
    end

    def split_text(text : String) : Array(String)
      split_text_internal(text, @separators)
    end

    def split_documents(docs : Array(Core::Document)) : Array(Core::Document)
      chunks = Array(Core::Document).new
      docs.each do |doc|
        split_text(doc.page_content).each do |chunk_text|
          chunks << Core::Document.new(chunk_text, doc.metadata.dup)
        end
      end
      chunks
    end

    private def split_text_internal(text : String, seps : Array(String)) : Array(String)
      # Recursive splitting algorithm according to the maximum size
      # [full implementation detailed in Sprint 3]
    end
  end
end
```

> **Updated (2026-11 review)**: `TextSplitter#keep_separator?` (default `true` for `RecursiveCharacterTextSplitter` / `MarkdownTextSplitter`, `false` for `CharacterTextSplitter`, as in LangChain.py) attaches the separator to the following segment — a Markdown chunk starting at a heading keeps its `# `; merging then happens without an additional separator. `split_documents` derives a unique id per chunk (`"<id>:<rank>"`) instead of duplicating the document id.

#### File: `src/langchain/rag/vector_stores/in_memory_vector_store.cr`
In-memory vector store using native cosine similarity:
```crystal
module LangChain::RAG
  class InMemoryVectorStore
    struct Entry
      getter document : Core::Document
      getter embedding : Array(Float64)

      def initialize(@document : Core::Document, @embedding : Array(Float64))
      end
    end

    getter entries = Array(Entry).new
    getter embeddings_model : BaseEmbeddings

    def initialize(@embeddings_model : BaseEmbeddings)
    end

    def add_documents(docs : Array(Core::Document))
      texts = docs.map(&.page_content)
      vectors = @embeddings_model.embed_documents(texts)

      docs.each_with_index do |doc, i|
        @entries << Entry.new(doc, vectors[i])
      end
    end

    def similarity_search(query : String, k : Int32 = 4) : Array(Tuple(Core::Document, Float64))
      query_vec = @embeddings_model.embed_query(query)

      scored = @entries.map do |entry|
        score = MathUtils.cosine_similarity(query_vec, entry.embedding)
        {entry.document, score}
      end

      scored.sort_by { |_, score| -score }.first(k)
    end
  end
end
```

#### File: `src/langchain/rag/retrievers/vector_retriever.cr`
Exposing the vector store as a `Runnable(String, Array(Core::Document))`, composable in an LCEL RAG chain:
```crystal
module LangChain::RAG
  class VectorRetriever
    include Core::Runnable(String, Array(Core::Document))

    def initialize(@store : InMemoryVectorStore, @k : Int32 = 4)
    end

    def invoke(input : String, config : Core::RunnableConfig? = nil) : Array(Core::Document)
      @store.similarity_search(input, k: @k).map(&.first)
    end
  end
end
```

---

### 2.9 Autonomous Agents & Middlewares

> **Done (streaming)**: `ToolCallingAgent#run_stream` — `AgentStreamEvent`
> events (`TextDelta`, `ToolCallRequested`, `ToolResult`,
> `Final`) as they arrive; `run` and `run_stream` share an
> `execute(..., streaming)` with strictly identical semantics (tool re-binding
> per execution, memory deferred until success, middlewares,
> max iterations). `AgentExecutor#run_stream` delegates; the LCEL `Runnable#stream`
> remains the degraded fallback (agent events are not `AIMessage`s).

#### File: `src/langchain/agents/state.cr`
```crystal
module LangChain::Agents
  class AgentState
    property messages : Array(Core::Message)
    property iteration : Int32
    property max_iterations : Int32
    property extra : Hash(String, JSON::Any)

    def initialize(
      @messages : Array(Core::Message) = [] of Core::Message,
      @max_iterations : Int32 = 15
    )
      @iteration = 0
      @extra = Hash(String, JSON::Any).new
    end
  end
end
```

#### File: `src/langchain/agents/middleware.cr`
Interception system (logging, guards, limits):
```crystal
module LangChain::Agents
  abstract class AgentMiddleware
    abstract def before_step(state : AgentState)
    abstract def after_step(state : AgentState, step_message : Core::Message)
  end
end
```

#### File: `src/langchain/agents/tool_calling_agent.cr`
Autonomous ReAct execution loop with recursive resolution of tool calls. Accepts an optional `BaseChatHistory?` (cf. §2.11) for continuity between sessions:
```crystal
module LangChain::Agents
  class ToolCallingAgent
    getter model : Core::BaseChatModel
    getter tools : Core::ToolRegistry
    getter middlewares : Array(AgentMiddleware)

    def initialize(
      @model : Core::BaseChatModel,
      @tools : Core::ToolRegistry,
      @middlewares = [] of AgentMiddleware,
      @history : Memory::BaseChatHistory? = nil,
      @tool_choice : Core::ToolChoice? = nil,
      @handle_tool_errors : Bool = true
    )
      # Review: tools are re-bound on each `run` (a tool registered
      # late stays exposed to the model).
      # Review: a constraining `tool_choice` (`required`, forced tool) only
      # applies to the 1st turn — relaxed to `auto` afterwards (flag
      # `disable_parallel_tool_use` preserved), otherwise no final answer.
    end

    def run(user_prompt : String, system_prompt : String? = nil) : Core::AIMessage
      state = AgentState.new
      if sys = system_prompt
        state.messages << Core::SystemMessage.new(sys)
      end

      # Memory: context of previous turns, then recording of this turn
      if history = @history
        history.messages.each { |m| state.messages << m }
        history.add_message(Core::HumanMessage.new(user_prompt))
      end
      state.messages << Core::HumanMessage.new(user_prompt)

      loop do
        state.iteration += 1
        if state.iteration > state.max_iterations
          raise Errors::AgentMaxIterationsError.new("Maximum number of iterations reached (#{state.max_iterations})")
        end

        @middlewares.each(&.before_step(state))

        # LLM call with tools passed (Array(Message) convenience overload, cf. §2.4)
        ai_message = @model_with_tools.invoke(state.messages)
        state.messages << ai_message

        @middlewares.each(&.after_step(state, ai_message))

        # If the AI calls no tools, the final answer is ready
        unless ai_message.has_tool_calls?
          @history.try(&.add_message(ai_message))
          return ai_message
        end

        # Execution of the required tools. `handle_tool_errors` (default):
        # ToolExecutionError / ToolNotFoundError → error ToolMessage
        # (`status: Error` → Anthropic `tool_result.is_error`) returned to the
        # model (it corrects itself); infrastructure failures propagate.
        ai_message.tool_calls.not_nil!.each do |tc|
          tool_result = @tools.execute(tc.function.name, tc.function.arguments)
          tool_msg = Core::ToolMessage.new(tool_result, tool_call_id: tc.id, name: tc.function.name)
          state.messages << tool_msg
        end
      end
    end
  end
end
```

---

### 2.10 MCP Client (Model Context Protocol)

Makes it possible to expose tools provided by MCP servers (stdio or HTTP/SSE) directly in `langchain.cr`:

```crystal
module LangChain::MCP
  class MCPClient
    # JSON-RPC 2.0 dialogue over Stdio
    def initialize(@command : String, @args : Array(String) = [] of String)
    end

    def list_tools : Array(Core::Tool)
      # "tools/list" call and dynamic instantiation of Core::Tool wrappers
    end
  end
end
```

> **Implemented** (`src/langchain/mcp/client.cr`, stdio): `initialize` → `notifications/initialized` handshake; response matching by `id`; a SINGLE reader fiber feeding a channel (after an `MCPTimeoutError`, the late response is ignored — the client stays in sync); server-initiated requests answered (`ping` → `{}`, others → `-32601`), never confused with the expected response; `nextCursor` pagination in `list_tools`; `isError` result text; lock-free `close` (unblocks a pending request) then child-process `terminate` + `wait`.

---

### 2.11 Conversation Memory (Chat History)

> **Done (persistence)**: `Memory::FileChatHistory.new(path, window: nil)` —
> JSON file as source of truth, COMPLETE atomic rewrite on each
> mutation (temporary file in the same directory + `File.rename`), multi-fiber mutex,
> optional window (the file keeps everything, `messages` exposes the last
> `window`), `Errors::PersistenceError` on a corrupt/unreadable file.
> Non-goals: SQLite/Redis (companion shards on this pattern),
> multi-sessions, JSONL append.
> **Updated (2026-11 review)**: `FileChatHistory` overrides `add_messages`
> and `from_json` (ONE atomic rewrite; failure → previous history
> intact, instead of the base contract's `clear` + N `add_message`);
> `messages` returns a copy read under lock.

Module present in the tree since v1.0 of the plan but with no specification or deliverable — the review brought it back into scope (Sprint 4). Persistence relies on the polymorphic `Message.parse` / `Array(Message).from_json` factory (§2.1).

#### File: `src/langchain/memory/base_chat_history.cr`
```crystal
module LangChain::Memory
  abstract class BaseChatHistory
    abstract def messages : Array(Core::Message)
    abstract def add_message(message : Core::Message) : Nil
    abstract def clear : Nil

    def add_messages(msgs : Array(Core::Message)) : Nil
      msgs.each { |m| add_message(m) }
    end

    # Serialization for persistence (file, Redis, ...)
    def to_json : String
      messages.to_json
    end

    # Loading INTO this instance (via the polymorphic factory, §2.1) —
    # `WindowBufferMemory` thus keeps its sliding window on loading.
    def from_json(json : String) : self
      parsed = Array(Core::Message).from_json(json)
      clear
      parsed.each { |message| add_message(message) }
      self
    end
  end
end
```

#### File: `src/langchain/memory/in_memory_chat_history.cr`
```crystal
module LangChain::Memory
  class InMemoryChatHistory < BaseChatHistory
    getter messages = Array(Core::Message).new

    def add_message(message : Core::Message) : Nil
      @messages << message
    end

    def clear : Nil
      @messages.clear
    end
  end
end
```

#### File: `src/langchain/memory/window_buffer_memory.cr`
Keeps only the last `k` exchanges (context and cost control):
```crystal
module LangChain::Memory
  class WindowBufferMemory < BaseChatHistory
    getter messages = Array(Core::Message).new
    getter k : Int32

    def initialize(@k : Int32 = 10)
    end

    def add_message(message : Core::Message) : Nil
      @messages << message
      @messages.shift if @messages.size > @k
    end

    def clear : Nil
      @messages.clear
    end
  end
end
```
> **Agent integration**: `ToolCallingAgent` accepts an optional `BaseChatHistory?`; before the model call, the history is prepended to the messages of the current session.

---

## 3. Implementation Roadmap (Sprints & Deliverables)

```mermaid
gantt
    title langchain.cr Development Plan
    dateFormat  YYYY-MM-DD
    section Phase 0: Foundations
    Core & Messages              :s0_1, 2026-10-24, 2d
    Prompts & Templates          :s0_2, after s0_1, 2d
    LCEL & Runnables             :s0_3, after s0_2, 3d
    section Phase 1: Providers
    ClientPool & SSEReader       :s1_1, after s0_3, 2d
    OpenAI & Compatible          :s1_2, after s1_1, 3d
    Local Ollama                 :s1_3, after s1_2, 2d
    Anthropic Messages API       :s1_4, after s1_3, 3d
    section Phase 2: Tools
    BaseTool & ToolRegistry      :s2_1, after s1_4, 2d
    Structured Output            :s2_2, after s2_1, 2d
    section Phase 3: RAG
    Documents & TextSplitters    :s3_1, after s2_2, 3d
    InMemoryVectorStore          :s3_2, after s3_1, 3d
    section Phase 4: Agents
    AgentState & Middlewares     :s4_1, after s3_2, 2d
    ToolCallingAgent ReAct Loop  :s4_2, after s4_1, 3d
    Conversation Memory          :s4_2b, after s4_2, 1d
    MCP Client                   :s4_3, after s4_2b, 3d
    section Phase 5: Acceptance
    Examples & Benchmarks        :s5_1, after s4_3, 3d
    Documentation & Shards       :s5_2, after s5_1, 2d
```

### Sprint 0: Core & Typed Contracts (Phase 0)
- **Goal**: Have the fundamental structures for messages, prompts and LCEL composition chains validated by `crystal spec`.
- **Deliverables**:
  1. `src/langchain/core/message_role.cr`
  2. `src/langchain/core/token_usage.cr`
  3. `src/langchain/core/tool_call.cr`
  4. `src/langchain/core/message.cr` (with the polymorphic `Message.parse` factory)
  5. `src/langchain/core/prompt_value.cr`
  6. `src/langchain/core/prompts/prompt_template.cr`
  7. `src/langchain/core/prompts/chat_prompt_template.cr`
  8. `src/langchain/core/runnables/runnable.cr`, `chain.cr`, `lambda.cr`
  9. `src/langchain/core/output_parsers/string_parser.cr`, `json_parser.cr`
  10. `src/langchain/errors.cr`
  11. `.github/workflows/ci.yml` — **CI from Sprint 0** (`crystal spec` + `crystal tool format --check` on every push)
- **Acceptance Criteria**:
  - `prompt | parser` compiles and works (typed contracts on `PromptValue`, cf. §2.3/§2.4). Performance: criterion deferred to the Sprint 5 benchmark.
  - Variable substitution **in a single pass**: a value containing `{other_var}` is not re-substituted; clear exception raised if a declared variable is missing.
  - JSON serialization of all message types **and polymorphic reading back**: `Message.parse` and `Array(Message).from_json` return the right subtypes (full round-trip tested).

### Sprint 1: Providers & SSE Streaming (Phase 1)
- **Goal**: Connect `langchain.cr` to real LLM APIs (OpenAI, Ollama, Anthropic) with full streaming support.
- **Deliverables**:
  1. `src/langchain/providers/client_pool.cr` (real keep-alive pool, cf. §2.5)
  2. `src/langchain/providers/sse_reader.cr`
  3. `src/langchain/providers/openai_compatible/`
  4. `src/langchain/providers/openai/`
  5. `src/langchain/providers/ollama/`
  6. `src/langchain/providers/anthropic/`
- **HTTP test strategy**: local HTTP stub server (stdlib `HTTP::Server`) so as not to depend on a third-party shard at runtime; the `webmock` shard remains allowed as a **dev-dependency** if the stub becomes too heavy to maintain.
- **Acceptance Criteria**:
  - `model.invoke(messages)` returns a conforming `AIMessage` (content, `tool_calls`, `usage`).
  - `model.stream(messages) { |chunk| ... }` displays tokens in real time **and emits `tool_call_chunks`**; the final `AIMessage` carries the reconstructed tool-calls (merged by index, cf. §2.5).
  - Graceful handling of 401 (Auth), 429 (Rate Limit) and 500+ codes: typed errors, **retry with exponential backoff + jitter** honouring `Retry-After` (verified by a stub that fails N times then succeeds).
  - Keep-alive reuse verified: N successive invocations consume strictly fewer than N connections (stub connection counter).
  - `batch` over 20 prompts with `max_concurrency: 5`: order preserved, at most 5 simultaneous calls observed, an error cleanly propagated to the caller.

### Sprint 2: Tools & Structured Output (Phase 2)
- **Goal**: Allow LLMs to invoke functions and extract Crystal types.
- **Deliverables**:
  1. `src/langchain/core/tools/base_tool.cr`
  2. `src/langchain/core/tools/tool_registry.cr`
  3. `src/langchain/core/tools/dsl.cr`
  4. `src/langchain/core/output_parsers/serializable_parser.cr`
- **Acceptance Criteria**:
  - Tool definitions generate a schema conforming to the OpenAPI/OpenAI Tools specification.
  - Automatic deserialization of tool arguments into `JSON::Serializable` structs.

### Sprint 3: RAG & Text Splitting (Phase 3)
- **Goal**: Provide a complete in-memory document semantic-search building block.
- **Deliverables**:
  1. `src/langchain/core/documents/document.cr`
  2. `src/langchain/rag/text_splitters/character_splitter.cr`
  3. `src/langchain/rag/text_splitters/recursive_splitter.cr`
  4. `src/langchain/rag/text_splitters/markdown_splitter.cr`
  5. `src/langchain/rag/embeddings/base_embeddings.cr`
  6. `src/langchain/rag/vector_stores/in_memory_vector_store.cr`
  7. `src/langchain/rag/vector_stores/math_utils.cr`
  8. `src/langchain/rag/retrievers/vector_retriever.cr`
- **Acceptance Criteria**:
  - Splitting respecting `chunk_size` and `chunk_overlap`.
  - Exact and fast cosine-similarity computation (top-K search).
  - `VectorRetriever` composable in LCEL: `retriever | LambdaRunnable(...)` compiles and returns the relevant documents.

### Sprint 4: Autonomous Agents, Memory & MCP (Phase 4)
- **Goal**: Assemble the ReAct agent loop, conversation memory and Model Context Protocol interoperability.
- **Deliverables**:
  1. `src/langchain/agents/state.cr`
  2. `src/langchain/agents/middleware.cr`
  3. `src/langchain/agents/tool_calling_agent.cr`
  4. `src/langchain/agents/agent_executor.cr`
  5. `src/langchain/memory/base_chat_history.cr`
  6. `src/langchain/memory/in_memory_chat_history.cr`
  7. `src/langchain/memory/window_buffer_memory.cr`
  8. `src/langchain/mcp/types.cr`
  9. `src/langchain/mcp/client.cr`
  10. `src/langchain/mcp/tool_adapter.cr`
- **Acceptance Criteria**:
  - The agent solves a multi-step problem involving 2 successive tools without human intervention.
  - Forced stop if `max_iterations` is exceeded.
  - `WindowBufferMemory`: keeps only the last k messages; full JSON round-trip via the polymorphic factory.
  - An agent with memory restores the context of a previous turn (conversation over 2 `run` calls).

### Sprint 5: Polish, Documentation & Examples (Phase 5)
- **Goal**: Publish a 0.1.0 release ready for the community.
- **Deliverables**:
  1. 8 runnable examples in `examples/`
  2. Complete API documentation generated by `crystal doc`
  3. Measured benchmarks (the performance criterion deferred from Sprint 0): `batch` throughput (messages/s at fixed concurrency), streaming first-token latency, LCEL overhead vs direct calls — published in `benchmarks/README.md`
  4. Check availability of the `langchain` name on the shard registry (dots being forbidden, `langchain.cr` is not a valid name; plan a publishing alias in case of collision)
- **Note**: CI (`crystal spec` + `crystal tool format`) is in place from Sprint 0.

---

## 4. Concurrency, Memory & Error Handling

### 4.1 Crystal Concurrency Model (CSP)
- Every network call runs in a **Fiber**. The main thread is never blocked.
- Batching (`batch`, cf. §2.2) bounds concurrency via a token channel (`max_concurrency`, default 5) and collects results in a `Channel` with strict preservation of the inputs' original order. **Error propagation**: a failing `invoke` interrupts neither the other fibers nor the caller; the exception travels through the channel and is raised at the end of the batch (first by index).
- Streaming can be consumed either via a closure block, or via a `Channel(AIMessageChunk)` allowing producer/consumer decoupling.
- `RunnableConfig.timeout` is applied by providers via a `select` with `timeout` around the network call; `tags` and `metadata` are consumed by agent middlewares (§2.9) for tracing purposes. These three fields were declared but dead in v1.0 of the plan — they are now wired up.

### 4.2 Error Hierarchy (`src/langchain/errors.cr`)
```crystal
module LangChain::Errors
  class Error < Exception; end
  class APIError < Error
    getter status_code : Int32
    def initialize(@status_code : Int32, message : String)
      super("API Error (#{@status_code}): #{message}")
    end
  end
  class AuthenticationError < APIError; end
  class RateLimitError < APIError; end
  class ToolNotFoundError < Error; end
  class ToolExecutionError < Error; end
  class OutputParserError < Error; end
  class AgentMaxIterationsError < Error; end
end
```

### 4.3 Decisions from the code review (November 2026)

| Topic | Decision |
|---|---|
| Streaming errors | `ChunkChannel` (subclass of `Channel(AIMessageChunk)`): the producer's error is re-raised at the consumer at end of stream; an SSE `error` event (Anthropic `{"type":"error"}`, OpenAI `{"error":…}`) raises the typed error (`StreamErrors`, equivalent status: 429 → `RateLimitError`, `overloaded_error` → 529). |
| Streaming contract | `BaseChatModel#stream(messages, config = nil, &)`: `config.timeout` applied to the stream; final `AIMessage` with `usage` (OpenAI `stream_options.include_usage`, Anthropic `message_start`/`message_delta`). |
| Agents | `handle_tool_errors` (default): correctable errors → `ToolMessage(status: Error)`; constraining `tool_choice` limited to the 1st turn; `RunnableConfig` propagated (model, `AgentState#config` for middlewares, `AgentExecutor#invoke`). |
| OpenAI | `temperature` / `max_tokens` sent only if set; `OpenAIChatModel` → `max_completion_tokens`. |
| Retries | `max_retries` = number of RETRY attempts (3 → 4 requests); capped wait (`max_retry_delay`, 30 s). |
| Schemas | `@[JSON::Field(key:)]` key, `ignore`/`ignore_deserialize` fields omitted, recursive `items`, enums → `string` + `enum`. |
| JSON sanitizer | The first opened structure (`{` or `[`) wins (arrays of objects). |
| Prompts | Literal `{{`/`}}`; `MessagesPlaceholder` + `with_messages`/`with_history`. |
| Splitters | `keep_separator` (default `true` for recursive/Markdown); chunk ids `"<id>:<rank>"`. |
| MCP | Single reader fiber (resync after timeout), server requests answered (`ping`), `nextCursor` pagination, lock-free `close` + `wait`. |
| Memory | `FileChatHistory#from_json`/`add_messages` in one atomic write; `messages` copy read under lock. |
| LCEL | Zero-cost tracing outside callbacks (lazy `inspect`); `batch` rejects `max_concurrency < 1`. |
| LCEL — streaming | `Proc` sinks (`stream_into` / `consume_into`) instead of `yield` blocks: homogeneous chains are streamable; `break` forbidden in LCEL `stream`. The aggregated message of a consuming chain keeps `tool_calls` and `usage`. |
| LCEL — `Chain` | Links captured as typed `Proc`s at construction (Crystal 1.18 virtual-dispatch bug on module-typed ivars). |
| LCEL — fallback | A downstream link without delta semantics receives the COMPLETE upstream value (concatenated `String` deltas), once; an interrupted consumer (exception) closes the channel — producer and HTTP connection freed. |
| Transport | The `base_url` path (`/v1`, `/api/v1`) prefixes every request; retries extended to 408 and 529. |
| Robustness | Plain-string SSE error raised; empty `AIMessage` omitted on the Anthropic side; streamed `tool_call` without `index`/`id` tolerated, without name → `MalformedResponseError`; empty arguments → `"{}"`; `batch` with nullable output; `repair_attempts` < 0 rejected; recursive strictifier over `$defs`/`definitions`/`anyOf`/`oneOf`/`allOf`. |

---

## 5. Acceptance Matrix & Test Suites

| Module | Spec File | Key Scenarios to Validate |
|---|---|---|
| **Messages** | `spec/core/messages_spec.cr` | Roles, JSON serialization (nullables omitted), `AIMessageChunk` instantiation, chunk merging (`+`), structural equality, **polymorphic round-trip** (`Message.parse`, `Array(Message).from_json`). |
| **Prompts** | `spec/core/prompts_spec.cr` | `{vars}` extraction, exception raised on missing variable, multi-role rendering, **no re-injection** (value containing `{other_var}`), `Tool` role explicitly rejected, `{{ }}` escapes, `MessagesPlaceholder` (provided, bound via `with_history`, optional, unbound copy). |
| **LCEL** | `spec/core/runnables_spec.cr` | `a \| b \| c` composition (`PromptValue` contract), config propagation, **bounded** `batch` (`max_concurrency` respected, `< 1` rejected), order preserved, **exception propagated to the caller without blocking**, stream errors re-raised at the consumer (`ChunkChannel`), lazy tracing (`callbacks_spec`). |
| **SSE Reader** | `spec/providers/sse_reader_spec.cr` | Line splitting, `data: [DONE]` handling, tolerance for empty lines. |
| **Providers** | `spec/providers/*_spec.cr` | Local HTTP stub, successful response parsing (content + `tool_calls` + `usage`), typed 401/429 errors, **retry with `Retry-After`** (capped), **streaming of merged tool-calls**, usage and timeout in streaming, SSE `error` events, `temperature`/`max_completion_tokens`, Anthropic `is_error`, defensive embeddings, pool keep-alive reuse. |
| **Tools** | `spec/core/tools_spec.cr` | Validity of the generated JSON schema (`JSON::Field(key:)` key, `ignore`, `items`, enums, strict mode), JSON parameter mapping, execution, internal tool errors not blamed on the arguments. |
| **Splitters** | `spec/rag/text_splitters_spec.cr` | Recursive splitting preserving overlap, no exceeding of `chunk_size`, `keep_separator` (Markdown headings), unique chunk ids. |
| **Vector Store** | `spec/rag/in_memory_vector_store_spec.cr` | Orthogonal vectors (score 0.0), identical vectors (score 1.0), sorting by descending score. |
| **Retriever** | `spec/rag/vector_retriever_spec.cr` | LCEL `retriever \| lambda` composition, return of the `k` most relevant documents. |
| **Agent** | `spec/agents/tool_calling_agent_spec.cr` | Multi-turn loop, `tool_calls` capture, `ToolMessage` injection, stop on final answer, `max_iterations`, `handle_tool_errors` (errors returned to the model, infrastructure failures propagated), `tool_choice` limited to the 1st turn, `RunnableConfig` propagation. |
| **Memory** | `spec/memory/chat_history_spec.cr` | Message addition, sliding window (`k`), `clear`, JSON round-trip via the polymorphic factory, conversation continuity over 2 turns. |
| **Persistence** | `spec/memory/file_chat_history_spec.cr` | Atomic write, reloading, window, `PersistenceError`, `add_messages`/`from_json` in one write (rollback on failure), `messages` copy. |
| **MCP** | `spec/mcp/client_spec.cr` | Handshake, matching by `id`, timeout then resync, server requests (`ping`, `-32601`), `nextCursor` pagination, `isError`, unblocking `close`. |
