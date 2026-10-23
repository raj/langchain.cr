# Plan d'Implémentation Détaillé — `langchain.cr`

> **Version** : 1.0  
> **Auteur** : Raj Deenoo  
> **Cible** : Crystal `>= 1.18.0`  
> **Statut** : Document de référence pour le développement pas-à-pas  

Ce document fournit les spécifications techniques exhaustives, les signatures d'API, l'arborescence des fichiers et la matrice des tests pour implémenter **`langchain.cr`**.

---

## Sommaire

1. [Architecture Générale & Arborescence des Fichiers](#1-architecture-générale--arborescence-des-fichiers)
2. [Spécifications Techniques des Modules Cibles](#2-spécifications-techniques-des-modules-cibles)
   - [2.1 Système de Messages & Métadonnées](#21-système-de-messages--métadonnées)
   - [2.2 LCEL Typé : `Runnable(Input, Output)`](#22-lcel-typé--runnableinput-output)
   - [2.3 Prompts & Templates](#23-prompts--templates)
   - [2.4 Modèles de Langage & Streaming](#24-modèles-de-langage--streaming)
   - [2.5 Adaptateurs Fournisseurs (Providers)](#25-adaptateurs-fournisseurs-providers)
   - [2.6 DSL d'Outils (Tools) & Schémas JSON](#26-dsl-doutils-tools--schémas-json)
   - [2.7 Structured Output Type-Safe](#27-structured-output-type-safe)
   - [2.8 Pipeline RAG (Documents, Splitters, Embeddings, Stores)](#28-pipeline-rag-documents-splitters-embeddings-stores)
   - [2.9 Agents Autonomes & Middlewares](#29-agents-autonomes--middlewares)
   - [2.10 Client MCP (Model Context Protocol)](#210-client-mcp-model-context-protocol)
3. [Feuille de Route d'Implémentation (Sprints & Livrables)](#3-feuille-de-route-dimplémentation-sprints--livrables)
4. [Gestion de la Concurrence, de la Mémoire & des Erreurs](#4-gestion-de-la-concurrence-de-la-mémoire--des-erreurs)
5. [Matrice de Recette & Suites de Tests](#5-matrice-de-recette--suites-de-tests)

---

## 1. Architecture Générale & Arborescence des Fichiers

### 1.1 Namespaces et Découpage

Le projet s'organise autour d'un module racine `LangChain` (avec un alias `Langchain = LangChain` pour la conformité avec le nom du shard) subdivisé en sous-modules thématiques étanches :

```
LangChain
├── Core
│   ├── Messages
│   ├── Prompts
│   ├── Runnables
│   ├── OutputParsers
│   └── Tools
├── Providers
│   ├── OpenAICompatible
│   ├── OpenAI
│   ├── Ollama
│   ├── Anthropic
│   └── OpenRouter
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

### 1.2 Arborescence Complète des Sources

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
│       │   │   ├── lambda.cr
│       │   │   ├── parallel.cr
│       │   │   └── fallback.cr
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
│   │   └── in_memory_vector_store_spec.cr
│   ├── agents/
│   │   ├── tool_calling_agent_spec.cr
│   │   └── middleware_spec.cr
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

## 2. Spécifications Techniques des Modules Cibles

### 2.1 Système de Messages & Métadonnées

#### Fichier : `src/langchain/core/message_role.cr`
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

#### Fichier : `src/langchain/core/token_usage.cr`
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

#### Fichier : `src/langchain/core/tool_call.cr`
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

#### Fichier : `src/langchain/core/message.cr`
```crystal
module LangChain::Core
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

---

### 2.2 LCEL Typé : `Runnable(Input, Output)`

En Crystal, l'opérateur pipe `|` est surchargé dans `Runnable(Input, Output)` pour composer des pipelines typés vérifiés au moment de la compilation.

#### Fichier : `src/langchain/core/runnables/config.cr`
```crystal
module LangChain::Core
  struct RunnableConfig
    getter tags : Array(String)
    getter metadata : Hash(String, String)
    getter max_concurrency : Int32?
    getter timeout : Time::Span?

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

#### Fichier : `src/langchain/core/runnables/runnable.cr`
```crystal
module LangChain::Core
  module Runnable(Input, Output)
    abstract def invoke(input : Input, config : RunnableConfig? = nil) : Output

    # Exécution parallèle non-bloquante via les Fibers Crystal
    def batch(inputs : Enumerable(Input), config : RunnableConfig? = nil) : Array(Output)
      concurrency = config.try(&.max_concurrency) || 5
      channel = Channel(Tuple(Int32, Output)).new
      results = Array(Output?).new(inputs.size, nil)

      inputs.each_with_index do |item, idx|
        spawn do
          output = invoke(item, config)
          channel.send({idx, output})
        end
      end

      inputs.size.times do
        idx, out_val = channel.receive
        results[idx] = out_val
      end

      results.map(&.not_nil!)
    end

    # Surcharge de l'opérateur pipe `|`
    def |(other : Runnable(Output, NextOutput)) forall NextOutput
      Chain(Input, Output, NextOutput).new(self, other)
    end
  end
end
```

#### Fichier : `src/langchain/core/runnables/chain.cr`
```crystal
module LangChain::Core
  class Chain(Input, Middle, Output)
    include Runnable(Input, Output)

    getter first : Runnable(Input, Middle)
    getter second : Runnable(Middle, Output)

    def initialize(@first : Runnable(Input, Middle), @second : Runnable(Middle, Output))
    end

    def invoke(input : Input, config : RunnableConfig? = nil) : Output
      intermediate = @first.invoke(input, config)
      @second.invoke(intermediate, config)
    end
  end
end
```

#### Fichier : `src/langchain/core/runnables/lambda.cr`
```crystal
module LangChain::Core
  class LambdaRunnable(Input, Output)
    include Runnable(Input, Output)

    def initialize(&@proc : Input, RunnableConfig? -> Output)
    end

    def self.new(&block : Input -> Output)
      new { |input, _config| block.call(input) }
    end

    def invoke(input : Input, config : RunnableConfig? = nil) : Output
      @proc.call(input, config)
    end
  end
end
```

---

### 2.3 Prompts & Templates

#### Fichier : `src/langchain/core/prompt_value.cr`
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

#### Fichier : `src/langchain/core/prompts/prompt_template.cr`
Remplacement strict des variables sous la forme `{nom_variable}`.
```crystal
module LangChain::Core
  class PromptTemplate
    include Runnable(Hash(String, String), StringPromptValue)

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
      result = @template
      values.each do |k, v|
        result = result.gsub("{#{k}}", v)
      end
      result
    end

    def invoke(input : Hash(String, String), config : RunnableConfig? = nil) : StringPromptValue
      StringPromptValue.new(format(input))
    end

    private def extract_variables(text : String) : Set(String)
      vars = Set(String).new
      text.scan(/\{([a-zA-Z0-9_]+)\}/) do |match|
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

#### Fichier : `src/langchain/core/prompts/chat_prompt_template.cr`
Permet de définir des gabarits de conversation combinant `SystemMessage` et `HumanMessage` paramétrés :
```crystal
module LangChain::Core
  class ChatPromptTemplate
    include Runnable(Hash(String, String), ChatPromptValue)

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

### 2.4 Modèles de Langage & Streaming

#### Fichier : `src/langchain/core/language_models/base_chat_model.cr`
La classe abstraite `BaseChatModel` hérite de `Runnable(Array(Message) | PromptValue, AIMessage)`.
```crystal
module LangChain::Core
  abstract class BaseChatModel
    include Runnable(Array(Message), AIMessage)

    # Invocation synchrone non-bloquante
    abstract def invoke(input : Array(Message), config : RunnableConfig? = nil) : AIMessage

    # Surcharge pratique pour accepter PromptValue directement
    def invoke(input : PromptValue, config : RunnableConfig? = nil) : AIMessage
      invoke(input.to_messages, config)
    end

    # Streaming par bloc (itérateur avec yield)
    abstract def stream(messages : Array(Message), &block : AIMessageChunk ->) : AIMessage

    # Streaming via Channel Crystal (CSP)
    def stream_channel(messages : Array(Message)) : Channel(AIMessageChunk)
      channel = Channel(AIMessageChunk).new
      spawn do
        begin
          stream(messages) do |chunk|
            channel.send(chunk)
          end
        ensure
          channel.close
        end
      end
      channel
    end

    # Association d'outils
    abstract def bind_tools(tools : Array(Tool)) : BaseChatModel
  end
end
```

---

### 2.5 Adaptateurs Fournisseurs (Providers)

#### Fichier : `src/langchain/providers/client_pool.cr`
Maintien d'un pool HTTP persistant (`keep-alive`) avec configuration de timeout adaptée aux LLM :
```crystal
module LangChain::Providers
  class ClientPool
    def self.build_client(uri : URI, timeout : Time::Span = 120.seconds) : HTTP::Client
      client = HTTP::Client.new(uri)
      client.connect_timeout = 15.seconds
      client.read_timeout = timeout
      client
    end
  end
end
```

#### Fichier : `src/langchain/providers/sse_reader.cr`
Composant autonome de parsing des flux SSE (`text/event-stream`) pour OpenAI, Ollama et Groq :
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

#### Fichier : `src/langchain/providers/openai_compatible/chat_model.cr`
Adaptateur générique réutilisable pour OpenAI, DeepSeek, Groq, OpenRouter, vLLM et Ollama v1 :
```crystal
module LangChain::Providers
  class OpenAICompatibleChatModel < Core::BaseChatModel
    property api_key : String
    property base_url : String
    property model : String
    property temperature : Float64
    property bound_tools : Array(Core::Tool)?

    def initialize(
      @model : String,
      @api_key : String = ENV.fetch("OPENAI_API_KEY", ""),
      @base_url : String = "https://api.openai.com/v1",
      @temperature : Float64 = 0.7
    )
    end

    def bind_tools(tools : Array(Core::Tool)) : BaseChatModel
      clone_model = self.dup
      clone_model.bound_tools = tools
      clone_model
    end

    def invoke(input : Array(Core::Message), config : Core::RunnableConfig? = nil) : Core::AIMessage
      payload = build_payload(input, stream: false)
      client = ClientPool.build_client(URI.parse(@base_url))

      response = client.post("/chat/completions", headers: default_headers, body: payload.to_json)
      handle_errors!(response)

      parse_chat_response(response.body)
    end

    def stream(messages : Array(Core::Message), &block : Core::AIMessageChunk ->) : Core::AIMessage
      payload = build_payload(messages, stream: true)
      client = ClientPool.build_client(URI.parse(@base_url))
      full_content = String::Builder.new

      client.post("/chat/completions", headers: default_headers, body: payload.to_json) do |response|
        handle_errors!(response)
        SSEReader.each_event(response.body_io) do |event_json|
          chunk_delta = parse_chunk_delta(event_json)
          if delta_text = chunk_delta.text
            full_content << delta_text
            yield Core::AIMessageChunk.new(delta_text)
          end
        end
      end

      Core::AIMessage.new(full_content.to_s)
    end

    private def default_headers : HTTP::Headers
      HTTP::Headers{
        "Authorization" => "Bearer #{@api_key}",
        "Content-Type"  => "application/json",
      }
    end

    private def build_payload(messages : Array(Core::Message), stream : Bool)
      body = {
        "model" => @model,
        "temperature" => @temperature,
        "stream" => stream,
        "messages" => messages.map { |m| serialize_message(m) }
      }
      if tools = @bound_tools
        # Injection des outils au format OpenAI standard
        body = body.merge({"tools" => tools.map(&.to_openai_schema)})
      end
      body
    end
  end
end
```

---

### 2.6 DSL d'Outils (Tools) & Schémas JSON

#### Fichier : `src/langchain/core/tools/base_tool.cr`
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

#### Fichier : `src/langchain/core/tools/dsl.cr`
Fournit des macros simples pour déclarer des outils fortement typés avec validation automatique des arguments :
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

Exemple d'utilisation :
```crystal
class CalculatorTool < LangChain::Core::Tool
  def name : String
    "calculator"
  end

  def description : String
    "Effectue une opération mathématique simple (addition, soustraction, multiplication, division)."
  end

  def parameters_schema : JSON::Any
    JSON.parse(%({
      "type": "object",
      "properties": {
        "expression": {"type": "string", "description": "L'expression à évaluer, ex: 2 + 2"}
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
    # Calcul sécurisé
    "42"
  end
end
```

---

### 2.7 Structured Output Type-Safe

Permet d'extraire des objets métier fortement typés en exploitant `T.from_json` :

```crystal
module LangChain::Core
  class StructuredOutputRunnable(T)
    include Runnable(Array(Message), T)

    def initialize(@model : BaseChatModel, @target_type : T.class)
    end

    def invoke(input : Array(Message), config : RunnableConfig? = nil) : T
      prompt_system = SystemMessage.new(
        "Vous devez répondre STRICTEMENT avec un objet JSON conforme sans aucun formatage Markdown."
      )
      all_messages = [prompt_system.as(Message)] + input
      ai_response = @model.invoke(all_messages, config)

      clean_json = sanitize_json(ai_response.content)
      T.from_json(clean_json)
    end

    private def sanitize_json(raw : String) : String
      raw.strip.sub(/^```json\s*/, "").sub(/\s*```$/, "")
    end
  end
end
```

---

### 2.8 Pipeline RAG (Documents, Splitters, Embeddings, Stores)

#### Fichier : `src/langchain/core/documents/document.cr`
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

#### Fichier : `src/langchain/rag/text_splitters/recursive_splitter.cr`
Portage du `RecursiveCharacterTextSplitter` de LangChain :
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
      # Algorithme de scission récursive selon la taille maximale
      # [implémentation complète détaillée au Sprint 3]
    end
  end
end
```

#### Fichier : `src/langchain/rag/vector_stores/in_memory_vector_store.cr`
Magasin vectoriel in-memory utilisant la similarité cosinus native :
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

---

### 2.9 Agents Autonomes & Middlewares

#### Fichier : `src/langchain/agents/state.cr`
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

#### Fichier : `src/langchain/agents/middleware.cr`
Système d'interception (logging, gardes, limitations) :
```crystal
module LangChain::Agents
  abstract class AgentMiddleware
    abstract def before_step(state : AgentState)
    abstract def after_step(state : AgentState, step_message : Core::Message)
  end
end
```

#### Fichier : `src/langchain/agents/tool_calling_agent.cr`
Boucle d'exécution ReAct autonome avec résolution récursive des appels d'outils :
```crystal
module LangChain::Agents
  class ToolCallingAgent
    getter model : Core::BaseChatModel
    getter tools : Core::ToolRegistry
    getter middlewares : Array(AgentMiddleware)

    def initialize(@model : Core::BaseChatModel, @tools : Core::ToolRegistry, @middlewares = [] of AgentMiddleware)
      @model_with_tools = @model.bind_tools(@tools.tools.values)
    end

    def run(user_prompt : String, system_prompt : String? = nil) : Core::AIMessage
      state = AgentState.new
      if sys = system_prompt
        state.messages << Core::SystemMessage.new(sys)
      end
      state.messages << Core::HumanMessage.new(user_prompt)

      loop do
        state.iteration += 1
        if state.iteration > state.max_iterations
          raise Errors::AgentMaxIterationsError.new("Nombre d'itérations maximum atteint (#{state.max_iterations})")
        end

        @middlewares.each(&.before_step(state))

        # Appel LLM avec transmission des outils
        ai_message = @model_with_tools.invoke(state.messages)
        state.messages << ai_message

        @middlewares.each(&.after_step(state, ai_message))

        # Si l'IA n'appelle pas d'outils, la réponse finale est prête
        unless ai_message.has_tool_calls?
          return ai_message
        end

        # Exécution des outils requis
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

### 2.10 Client MCP (Model Context Protocol)

Permet d'exposer des outils fournis par des serveurs MCP (stdio ou HTTP/SSE) directement dans `langchain.cr` :

```crystal
module LangChain::MCP
  class MCPClient
    # Dialogue JSON-RPC 2.0 sur Stdio
    def initialize(@command : String, @args : Array(String) = [] of String)
    end

    def list_tools : Array(Core::Tool)
      # Appel "tools/list" et instanciation dynamique de wrappers Core::Tool
    end
  end
end
```

---

## 3. Feuille de Route d'Implémentation (Sprints & Livrables)

```mermaid
gantt
    title Planning de Développement de langchain.cr
    dateFormat  YYYY-MM-DD
    section Phase 0 : Fondations
    Cœur & Messages (Core)       :s0_1, 2026-10-24, 2d
    Prompts & Gabarits           :s0_2, after s0_1, 2d
    LCEL & Runnables             :s0_3, after s0_2, 3d
    section Phase 1 : Providers
    ClientPool & SSEReader       :s1_1, after s0_3, 2d
    OpenAI & Compatible          :s1_2, after s1_1, 3d
    Ollama Local                 :s1_3, after s1_2, 2d
    Anthropic Messages API       :s1_4, after s1_3, 3d
    section Phase 2 : Outils
    BaseTool & ToolRegistry      :s2_1, after s1_4, 2d
    Structured Output            :s2_2, after s2_1, 2d
    section Phase 3 : RAG
    Documents & TextSplitters    :s3_1, after s2_2, 3d
    InMemoryVectorStore          :s3_2, after s3_1, 3d
    section Phase 4 : Agents
    AgentState & Middlewares     :s4_1, after s3_2, 2d
    ToolCallingAgent ReAct Loop  :s4_2, after s4_1, 3d
    MCP Client                   :s4_3, after s4_2, 3d
    section Phase 5 : Recette
    Exemples & Benchmarks        :s5_1, after s4_3, 3d
    Documentation & Shards       :s5_2, after s5_1, 2d
```

### Sprint 0 : Cœur & Contrats Typés (Phase 0)
- **Objectif** : Avoir les structures fondamentales de messages, prompts et chaînes de composition LCEL validées par `crystal spec`.
- **Livrables** :
  1. `src/langchain/core/message_role.cr`
  2. `src/langchain/core/token_usage.cr`
  3. `src/langchain/core/tool_call.cr`
  4. `src/langchain/core/message.cr`
  5. `src/langchain/core/prompt_value.cr`
  6. `src/langchain/core/prompts/prompt_template.cr`
  7. `src/langchain/core/prompts/chat_prompt_template.cr`
  8. `src/langchain/core/runnables/runnable.cr`, `chain.cr`, `lambda.cr`
  9. `src/langchain/core/output_parsers/string_parser.cr`, `json_parser.cr`
- **Critères d'Acceptation** :
  - `prompt | parser` compile et fonctionne sans allocation superflue.
  - Substitution de variables avec levée d'exception claire si variable absente.
  - Sérialisation/Désérialisation JSON sans faille pour tous les types de messages.

### Sprint 1 : Fournisseurs & Streaming SSE (Phase 1)
- **Objectif** : Connecter `langchain.cr` à de véritables APIs LLM (OpenAI, Ollama, Anthropic) avec support complet du streaming.
- **Livrables** :
  1. `src/langchain/providers/client_pool.cr`
  2. `src/langchain/providers/sse_reader.cr`
  3. `src/langchain/providers/openai_compatible/`
  4. `src/langchain/providers/openai/`
  5. `src/langchain/providers/ollama/`
  6. `src/langchain/providers/anthropic/`
- **Critères d'Acceptation** :
  - `model.invoke(messages)` retourne un `AIMessage` conforme.
  - `model.stream(messages) { |chunk| ... }` affiche les tokens en temps réel.
  - Gestion gracieuse des codes 401 (Auth), 429 (Rate Limit) et 500 (API Error).

### Sprint 2 : Outils & Structured Output (Phase 2)
- **Objectif** : Permettre aux LLMs d'invoquer des fonctions et d'extraire des types Crystal.
- **Livrables** :
  1. `src/langchain/core/tools/base_tool.cr`
  2. `src/langchain/core/tools/tool_registry.cr`
  3. `src/langchain/core/tools/dsl.cr`
  4. `src/langchain/core/output_parsers/serializable_parser.cr`
- **Critères d'Acceptation** :
  - Les définitions d'outils génèrent un schéma conforme à la spécification OpenAPI/OpenAI Tools.
  - Désérialisation automatique des arguments d'outils vers des structs `JSON::Serializable`.

### Sprint 3 : RAG & Découpage de Texte (Phase 3)
- **Objectif** : Fournir une brique complète de recherche sémantique documentaire in-memory.
- **Livrables** :
  1. `src/langchain/core/documents/document.cr`
  2. `src/langchain/rag/text_splitters/character_splitter.cr`
  3. `src/langchain/rag/text_splitters/recursive_splitter.cr`
  4. `src/langchain/rag/text_splitters/markdown_splitter.cr`
  5. `src/langchain/rag/embeddings/base_embeddings.cr`
  6. `src/langchain/rag/vector_stores/in_memory_vector_store.cr`
  7. `src/langchain/rag/vector_stores/math_utils.cr`
- **Critères d'Acceptation** :
  - Découpage avec respect de `chunk_size` et `chunk_overlap`.
  - Calcul de similarité cosinus exact et rapide (recherche top-K).

### Sprint 4 : Agents Autonomes & MCP (Phase 4)
- **Objectif** : Assembler la boucle d'agent ReAct et l'interopérabilité Model Context Protocol.
- **Livrables** :
  1. `src/langchain/agents/state.cr`
  2. `src/langchain/agents/middleware.cr`
  3. `src/langchain/agents/tool_calling_agent.cr`
  4. `src/langchain/mcp/client.cr`
- **Critères d'Acceptation** :
  - L'agent résout un problème multi-étapes impliquant 2 outils successifs sans intervention humaine.
  - Arrêt forcé si `max_iterations` est dépassé.

### Sprint 5 : Polissage, Documentation & Exemples (Phase 5)
- **Objectif** : Publier une version 0.1.0 prête pour la communauté.
- **Livrables** :
  1. 8 exemples exécutables dans `examples/`
  2. Documentation d'API complète générée par `crystal doc`
  3. GitHub Actions CI pour `crystal spec` et `crystal tool format`

---

## 4. Gestion de la Concurrence, de la Mémoire & des Erreurs

### 4.1 Modèle de Concurrence Crystal (CSP)
- Tout appel réseau s'exécute dans une **Fiber**. Le thread principal n'est jamais bloqué.
- Le batching (`batch`) s'appuie sur un pool borné de fibers et un `Channel` typé pour collecter les résultats avec préservation stricte de l'ordre d'origine des entrées.
- Le streaming peut être consommé soit par block à clôture, soit via un `Channel(AIMessageChunk)` permettant un découplage producteur/consommateur.

### 4.2 Hiérarchie des Erreurs (`src/langchain/errors.cr`)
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

---

## 5. Matrice de Recette & Suites de Tests

| Module | Fichier Spec | Scénarios Clés à Valider |
|---|---|---|
| **Messages** | `spec/core/messages_spec.cr` | Rôles, sérialisation JSON, instanciation `AIMessageChunk`, égalité structurelle. |
| **Prompts** | `spec/core/prompts_spec.cr` | Extraction de `{vars}`, levée d'exception sur variable manquante, rendu multi-rôles. |
| **LCEL** | `spec/core/runnables_spec.cr` | Composition `a \| b \| c`, propagation des configs, exécution `batch` concurrente ordonnée. |
| **SSE Reader** | `spec/providers/sse_reader_spec.cr` | Découpage des lignes, gestion de `data: [DONE]`, tolérance aux lignes vides. |
| **Fournisseurs** | `spec/providers/openai_spec.cr` | Mocking HTTP, parsing de réponse réussie, interception des erreurs HTTP 401/429. |
| **Tools** | `spec/core/tools_spec.cr` | Validité du schéma JSON OpenAPI généré, mapping des paramètres JSON, exécution. |
| **Splitters** | `spec/rag/text_splitters_spec.cr` | Découpage récursif avec préservation de l'overlap, non-dépassement de `chunk_size`. |
| **Vector Store** | `spec/rag/in_memory_vector_store_spec.cr` | Vecteurs orthogonaux (score 0.0), identiques (score 1.0), tri par score descendant. |
| **Agent** | `spec/agents/tool_calling_agent_spec.cr` | Boucle multi-tours, capture des `tool_calls`, injection des `ToolMessage`, arrêt sur réponse finale. |
