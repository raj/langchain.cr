# Plan d'Implémentation Détaillé — `langchain.cr`

> **Version** : 1.1 (revue technique du 2026-10-23 : correctifs LCEL, batch, sérialisation polymorphe, pool HTTP, retry, streaming des tool-calls)
> **Auteur** : Raj Deenoo  
> **Cible** : Crystal `>= 1.18.0`  
> **Statut** : Document de référence pour le développement pas-à-pas  

> **Note de revue** : tous les extraits de code de ce document marqués *« vérifié »* ont été compilés et exécutés sous Crystal 1.18.2. Les sections §2.2, §2.3, §2.4, §2.5 et §2.1 intègrent les correctifs issus de la revue (typage LCEL aligné sur `PromptValue`, constructeur `LambdaRunnable` à `Proc`, fabrique polymorphe `Message.parse`, `batch` borné avec propagation d'erreurs, pool HTTP réel, retry 429/5xx, fusion des tool-calls en streaming).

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
   - [2.11 Mémoire de Conversation (Chat History)](#211-mémoire-de-conversation-chat-history)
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
│   ├── OpenAICompatible   # générique : couvre aussi DeepSeek, Groq, OpenRouter, vLLM (changement de base_url)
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

> **Décision de périmètre 0.1** : il n'y a **pas** de namespace `OpenRouter` dédié — OpenRouter est un endpoint compatible OpenAI, consommé via `OpenAICompatibleChatModel` avec `base_url: "https://openrouter.ai/api/v1"`. Les `ParallelRunnable` et `RunnableFallback` (présents dans LangChain Python) sont **reportés post-0.1** pour maîtriser la surface d'API initiale.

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
> **Vérifié** (compilation + round-trip JSON sous Crystal 1.18.2). La désérialisation polymorphe passe par la fabrique `Message.parse` : le constructeur généré par `JSON::Serializable` ne peut pas instancier un `struct` abstrait.
```crystal
module LangChain::Core
  abstract struct Message
    include JSON::Serializable

    getter role : MessageRole
    getter content : String

    def initialize(@role : MessageRole, @content : String)
    end

    # Fabrique polymorphe : aiguille vers le sous-type selon le champ "role".
    # Nommée `parse` pour ne pas masquer le `from_json` précisément typé
    # (retournant `self`) que JSON::Serializable génère pour chaque sous-type.
    def self.parse(json : String) : Message
      from_pull(JSON::PullParser.new(json))
    end

    # Rend `Array(Message).from_json` fonctionnel (redéfinit le constructeur
    # par pull-parser, qui sinon tenterait d'allouer le struct abstrait).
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
      else                  raise ArgumentError.new("Rôle de message inconnu : #{role}")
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

    # Fusion de deux chunks (agrégation standard côté consommateur de streaming).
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

**Notes d'usage (issues de la revue)** :
- **Relecture d'une conversation persistée** : `Message.parse(json)` (message unique) ou `Array(Message).from_json(json)` (conversation complète) — cette dernière n'est fonctionnelle que grâce à la redéfinition de `self.new(pull)`. Après `parse`, le type statique est `Message` : downcaster via `.as(AIMessage)` pour accéder à `tool_calls`.
- **Sérialisation** : les champs nilables (`tool_calls`, `usage`, `name`) sont omis du JSON lorsqu'ils sont à `nil` — payload directement compatible avec l'API OpenAI.
- **Piège de typage** : un littéral `[HumanMessage.new("x")]` est typé `Array(HumanMessage)`, qui n'est **pas** un `Array(Message)` (générics invariants). Annoter les littéraux (`[msg] of Message`) ou construire via `to_messages` qui caste déjà `.as(Message)`.

---

### 2.2 LCEL Typé : `Runnable(Input, Output)`

En Crystal, l'opérateur pipe `|` est surchargé dans `Runnable(Input, Output)` pour composer des pipelines typés vérifiés au moment de la compilation.

> **Règle d'or (revue)** : pour que `prompt | model | parser` compile, les **sorties de templates sont `PromptValue`** (type abstrait, cf. §2.3) et les **entrées de modèles sont `PromptValue`** (cf. §2.4). Les autres maillons (`parsers`, `retrievers`, lambdas) typent librement leurs extrémités, mais toute jonction template→modèle passe par `PromptValue`. Les générics Crystal étant invariants, une union (`Array(Message) | PromptValue`) ou un sous-type précis (`StringPromptValue`) à la place du contrat **casse la compilation du pipe** — c'est le défaut corrigé par cette version du plan.

> **Streaming composé (ajout)** : `Runnable#stream(input, &block : Output ->)` —
> API publique à bloc CAPTURÉ, déléguée au point d'extension
> `stream_into(input, config, sink : Proc(Output, Nil))` (repli universel
> à émission unique) ; `Chain#stream_into` négocie un fast-path delta par
> prédicats (`chunk_producer?` / `chunk_consumer?` — NB : `responds_to?` ne
> rétrécit pas un type module) relié par canal (`stream_chunks_channel`
> producteur / `consume_channel` → `consume_into` consommateur).
> `(prompt | model | StringOutputParser).stream` livre les tokens au fil de
> l'eau ; toute autre composition se dégrade proprement. Les puits `Proc`
> (et non des blocs à `yield`, toujours inlinés) permettent de streamer une
> chaîne homogène (`lambda(String, String) | lambda(String, String)`) ;
> contrepartie : `break` est interdit dans le bloc de `stream` LCEL.
>
> **Contournement compilateur (Crystal 1.18)** : `Chain` ne dispatche
> jamais via des ivars typées par le module (`@first : Runnable(I, M)`).
> Le type virtuel d'une telle ivar est figé sur les implémentations
> connues au premier typage : si une hiérarchie de classes (parsers,
> modèles) inclut `Runnable(I, O)`, une classe générique instanciée ensuite
> (`LambdaRunnable(I, O)`, `Chain`) est dispatchée comme un membre de la
> hiérarchie — `model | parser` puis `model | lambda(AIMessage, String)` :
> le second `invoke` rendait le résultat du parser (ou segfault).
> `initialize`, instancié avec les types CONCRETS des maillons, capture
> leurs opérations dans des `Proc` typés.
>
> **Callbacks (ajout)** : `RunnableConfig(callbacks:)` + `RunnableEvent`
> (Start/End/Error, tags/metadata, reprs `inspect`) — instrumentation par
> STADES dans `Chain#invoke` : les chaînes imbriquées produisent l'arbre de
> spans complet sans toucher aux modèles. `Tracer` prêt à l'emploi. Hors v1 :
> événements Token, corrélation sous `batch` concurrent.

#### Fichier : `src/langchain/core/runnables/config.cr`
```crystal
module LangChain::Core
  struct RunnableConfig
    getter tags : Array(String)                  # consommés par les middlewares d'agent (traçage)
    getter metadata : Hash(String, String)       # consommés par les middlewares d'agent (traçage)
    getter max_concurrency : Int32?              # appliqué par Runnable#batch (borne de fibers)
    getter timeout : Time::Span?                 # appliqué par les providers (select autour de l'appel réseau)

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
> **Revue** : dans la v1.0, ces champs étaient déclarés mais jamais consommés. La v1.1 les raccorde — `max_concurrency` est utilisé par `batch` (§2.2), `timeout`/`tags`/`metadata` sont spécifiés au §4.1.

#### Fichier : `src/langchain/core/runnables/runnable.cr`
> **Vérifié** (compilation + tests d'ordre, de concurrence bornée et de propagation d'erreurs sous Crystal 1.18.2).
```crystal
module LangChain::Core
  module Runnable(Input, Output)
    abstract def invoke(input : Input, config : RunnableConfig? = nil) : Output

    DEFAULT_BATCH_CONCURRENCY = 5

    # Exécution parallèle via les Fibers Crystal, à concurrence BORNÉE.
    # Politique d'erreurs : toutes les entrées sont exécutées ; si au moins une
    # échoue, la première exception (par index croissant) est levée à l'issue.
    def batch(inputs : Enumerable(Input), config : RunnableConfig? = nil) : Array(Output)
      limit = config.try(&.max_concurrency) || DEFAULT_BATCH_CONCURRENCY
      permits = Channel(Nil).new(limit)
      limit.times { permits.send(nil) }

      items = inputs.to_a
      channel = Channel(Tuple(Int32, Output | Exception)).new

      items.each_with_index do |item, idx|
        permits.receive # attend un jeton : la concurrence ne dépasse jamais `limit`
        spawn do
          value : Output | Exception = begin
            invoke(item, config)
          rescue ex : Exception
            ex # propagée à l'appelant via le canal, sans tuer la fiber
          end
          # NB : libérer le jeton AVANT l'envoi du résultat. Sinon, dès que
          # items.size > limit, le main bloque sur permits.receive pendant que
          # la fiber bloque sur channel.send (canal non bufferisé) — attente
          # circulaire. Deadlock constaté par la spec `borne la concurrence`
          # lors du Sprint 0 et corrigé depuis.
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

    # Implémentation actuelle : maillons capturés en `Proc` typés dans
    # `initialize` (contournement compilateur, cf. ci-dessus) — esquisse :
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

#### Fichier : `src/langchain/core/runnables/lambda.cr`
> **Vérifié**. Le pattern initial (bloc capturé dans `initialize` + `self.new` de convenance à arité de bloc différente) **ne compile pas** (`wrong number of block parameters`) : on passe par un `Proc` positionnel.
```crystal
module LangChain::Core
  class LambdaRunnable(Input, Output)
    include Runnable(Input, Output)

    # Proc positionnel (et non bloc capturé) pour permettre le constructeur
    # de convenance ci-dessous sans conflit d'arité de bloc.
    def initialize(@proc : Proc(Input, RunnableConfig?, Output))
    end

    # Variante ergonomique : ignore la config.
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
> **Vérifié**. Deux correctifs de revue :
> 1. **`Output` = `PromptValue`** (le type abstrait) et non `StringPromptValue` — les générics Crystal étant invariants, `prompt | model` ne compilerait pas si le modèle attendait `StringPromptValue` précisément. Le retour covariant `StringPromptValue` de `invoke` reste autorisé.
> 2. **Substitution en passe unique** — les `gsub` séquentiels par variable permettaient l'injection (`{"a" => "{b}"}` re-substitué par la valeur de `b`). La forme bloc neutralise aussi l'interprétation des séquences `\1`.
>
> **Mis à jour (revue 2026-11)** : la passe unique reconnaît aussi les échappements `{{` / `}}` (accolades littérales, comme les f-strings Python) via `TOKEN_PATTERN = /\{\{|\}\}|\{([a-zA-Z0-9_]+)\}/` — `{{var}}` est le texte `{var}`, pas une variable.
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
      # Passe unique : une valeur contenant "{autre_var}" n'est PAS re-substituée,
      # et une variable inconnue reste littérale.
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

#### Fichier : `src/langchain/core/prompts/chat_prompt_template.cr`
> **Vérifié** (même correctif de typage que `PromptTemplate` : `Output` = `PromptValue`). Le rôle `Tool` lève désormais explicitement au lieu d'être silencieusement rendu en `HumanMessage`.
>
> **Mis à jour (revue 2026-11)** : les entrées sont `Array(MessageTemplate | MessagesPlaceholder)` (`getter entries` ; `message_templates` en est la vue filtrée). Un `MessagesPlaceholder("history", optional:)` insère une liste de messages, fournie à `format_messages(values, {"history" => msgs})` ou liée par `with_messages(name) { ... }` / `with_history(name, memory)` (relue à chaque rendu — l'entrée LCEL reste `Hash(String, String)`). Les gabarits sont pré-compilés à la construction.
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
            "Le rôle Tool n'est pas un gabarit : ajoutez des ToolMessage directement aux messages"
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

### 2.4 Modèles de Langage & Streaming

#### Fichier : `src/langchain/core/language_models/base_chat_model.cr`
> **Vérifié** (correctif majeur de revue). Le contrat LCEL du modèle est `Runnable(PromptValue, AIMessage)` : `Input` = `PromptValue` (le type abstrait), **pas** `Array(Message)` ni une union.
>
> **Pourquoi** : les générics Crystal sont invariants. Si le modèle exposait `Runnable(Array(Message), AIMessage)` avec une simple surcharge `invoke(PromptValue)`, l'opérateur `|` de `PromptTemplate` (qui exige `Runnable(StringPromptValue, ...)`) rejetterait le modèle — **`prompt | model` ne compilerait pas**, ce qui a été constaté à la compilation avec le design initial. Avec `Input = PromptValue` :
> - `prompt | model | parser` compile (les templates produisent des sous-types de `PromptValue`, admis par covariance du type de retour) ;
> - `model.invoke([...] of Message)` reste disponible via une surcharge de commodité, hors contrat LCEL.
```crystal
module LangChain::Core
  abstract class BaseChatModel
    include Runnable(PromptValue, AIMessage)

    # Le contrat LCEL : l'entrée est un PromptValue (String ou Chat)
    abstract def invoke(input : PromptValue, config : RunnableConfig? = nil) : AIMessage

    # Commodité (hors contrat LCEL) : accepte directement une liste de messages.
    def invoke(input : Array(Message), config : RunnableConfig? = nil) : AIMessage
      invoke(ChatPromptValue.new(input).as(PromptValue), config)
    end

    # Streaming par bloc (itérateur avec yield). `config.timeout` s'applique
    # au flux ; l'AIMessage final porte `usage` si le fournisseur le rapporte.
    abstract def stream(messages : Array(Message), config : RunnableConfig? = nil,
                        &block : AIMessageChunk ->) : AIMessage

    # Streaming via Channel Crystal (CSP). `ChunkChannel` (sous-classe de
    # `Channel(AIMessageChunk)`) porte l'erreur du producteur : les fragments
    # émis sont livrés, puis `receive?` RELANCE l'exception d'origine en fin
    # de flux (jamais avalée, jamais relancée dans la fiber). Même transport
    # pour le protocole delta de `Chain#stream`.
    def stream_channel(messages : Array(Message),
                       config : RunnableConfig? = nil) : Channel(AIMessageChunk)
      channel = ChunkChannel.new(STREAM_CHANNEL_BUFFER)
      spawn do
        begin
          stream(messages, config) { |chunk| channel.send(chunk) }
          channel.close
        rescue Channel::ClosedError
          # consommateur parti
        rescue ex
          channel.fail(ex)
        end
      end
      channel
    end

    # Association d'outils — `tool_choice` contrôle la politique d'appel
    # (nil = défaut API, cf. Core::ToolChoice : auto/none/required/tool).
    abstract def bind_tools(tools : Array(Tool), tool_choice : ToolChoice? = nil) : BaseChatModel

    # Contrainte de format de sortie (json_object / json_schema, cf.
    # Core::ResponseFormat) — concret : les modèles sans support lèvent
    # NotImplementedError (aucun casse des implémenteurs custom).
    def with_response_format(format : ResponseFormat) : BaseChatModel
      raise NotImplementedError.new(
        "#{self.class} ne supporte pas response_format (with_response_format)")
    end
  end
end
```

---

### 2.5 Adaptateurs Fournisseurs (Providers)

#### Fichier : `src/langchain/providers/client_pool.cr`
> **Vérifié** (emprunts concurrents et remplacement des connexions en échec testés). Vrai pool de connexions persistantes (`keep-alive`) : un canal borné de clients, un emprunt par fiber via `with_client`, remplacement de la connexion si une requête échoue. La version initiale (fabrique créant un client **par requête**) contredisait la promesse « keep-alive » — chaque appel aurait rouvert une connexion TCP/TLS.
```crystal
module LangChain::Providers
  class ClientPool
    getter base_url : URI

    def initialize(@base_url : URI, @pool_size : Int32 = 8, @timeout : Time::Span = 120.seconds)
      @idle = Channel(HTTP::Client).new(@pool_size)
      @pool_size.times { @idle.send(build_client) }
    end

    # Emprunte un client (bloque si le pool est épuisé), exécute le bloc,
    # remet le client au pool. En cas d'exception, la connexion —
    # potentiellement corrompue — est fermée et remplacée.
    def with_client(&block : HTTP::Client -> T) forall T
      client = @idle.receive
      begin
        result = block.call(client)
        @idle.send(client) # rend la connexion au pool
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
> **Note** : un client `HTTP::Client` n'est pas sûr pour un usage concurrent multi-fibers — d'où l'emprunt exclusif via `with_client` plutôt qu'un simple partage.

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
> **Vérifié en intégration** (compilation du modèle complet + `prompt \| model \| parser` + `serialize_message`/`parse_chat_response` sur payload OpenAI réel, sous Crystal 1.18.2 ; accumulateur de tool-calls, `handle_errors!` et `with_retries` testés isolément). Adaptateur générique réutilisable pour OpenAI, DeepSeek, Groq, OpenRouter, vLLM et Ollama v1 (`/v1/chat/completions`).
```crystal
module LangChain::Providers
  class OpenAICompatibleChatModel < Core::BaseChatModel
    RETRYABLE_STATUSES = {429, 500, 502, 503, 504}

    property api_key : String
    property base_url : String
    property model : String
    property temperature : Float64? # envoyé seulement si défini (modèles de raisonnement)
    property max_tokens : Int32?
    property top_p : Float64?
    property stop : Array(String)?
    property max_retries : Int32 = 3 # NOUVELLES tentatives : 3 → 4 requêtes au plus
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

    # --- Contrat LCEL (cf. §2.4) ---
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

    # --- Streaming : texte ET tool_calls (fusion par index) ---
    # (implémentation actuelle : timeout de `config`, `StreamErrors` sur les
    # payloads `{"error": ...}`, usage via `stream_options.include_usage`)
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

            # Fragments de texte
            if text = delta["content"]?.try(&.as_s?)
              unless text.empty?
                full_content << text
                yield Core::AIMessageChunk.new(text)
              end
            end

            # Fragments d'appels d'outils : id et name arrivent sur le premier
            # fragment, les arguments sont concaténés fragment par fragment.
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

    # --- Erreurs & retries ---
    private def handle_errors!(response : HTTP::Client::Response) : Nil
      return if response.status.success?
      case response.status_code
      when 401, 403 then raise Errors::AuthenticationError.new(response.status_code, response.body)
      when 429      then raise Errors::RateLimitError.new(response.status_code, response.body)
      else               raise Errors::APIError.new(response.status_code, response.body)
      end
    end

    # Backoff exponentiel + jitter ; respecte l'en-tête Retry-After (429),
    # plafonné à `max_retry_delay` (30 s). Après `max_retries` NOUVELLES
    # tentatives, `handle_errors!` lève l'erreur typée.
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
      # Garde via variable locale : `... if @ivar` seul ne rétrécit pas le type
      # nilable dans l'expression (constaté à la compilation lors de la revue).
      if max_tokens = @max_tokens
        # `max_tokens_key` : "max_tokens" (compatibles) ou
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

    # Sérialise un Message vers le format OpenAI (dispatch sur le type dynamique).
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
> **Notes** :
> - `JSON.parse(tc.to_json)` évite de décrire à la main la conversion `ToolCall` → `JSON::Any` ; si le coût de ce double passage devient mesurable, une construction manuelle remplacera cette astuce.
> - La surcharge `invoke(Array(Message))` de `BaseChatModel` (§2.4) couvre l'appel direct `model.invoke([...] of Message)`.
> - OpenRouter : `OpenAICompatibleChatModel.new("anthropic/claude-…", base_url: "https://openrouter.ai/api/v1", api_key: ENV["OPENROUTER_API_KEY"])`.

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

#### Fichier : `src/langchain/core/tools/tool_registry.cr`
> *(La v1.0 du plan présentait ce contenu sous le fichier `dsl.cr` ; `tool_registry.cr` est le bon emplacement. Le fichier `dsl.cr`, livré au Sprint 2, fournira des macros générant automatiquement le squelette ci-dessous — nom, description, schéma et `Args` sérializable.)*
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
> **Ajusté lors de la revue** : `Input` = `PromptValue` (composable après n'importe quel template via `|`), l'ivar inutilisé `@target_type` est supprimé, et `sanitize_json` gère les clôtures Markdown sans tag `json` ainsi que le JSON noyé dans du texte.

```crystal
module LangChain::Core
  class StructuredOutputRunnable(T)
    include Runnable(PromptValue, T)

    def initialize(@model : BaseChatModel)
    end

    def invoke(input : PromptValue, config : RunnableConfig? = nil) : T
      prompt_system = SystemMessage.new(
        "Vous devez répondre STRICTEMENT avec un objet JSON conforme sans aucun formatage Markdown."
      )
      all_messages = ([prompt_system.as(Message)] + input.to_messages)
      ai_response = @model.invoke(ChatPromptValue.new(all_messages).as(PromptValue), config)

      T.from_json(sanitize_json(ai_response.content))
    end

    private def sanitize_json(raw : String) : String
      cleaned = raw.strip
      # Clôtures Markdown ```json ... ``` ou ``` ... ```
      if cleaned.starts_with?("```")
        cleaned = cleaned.sub(/^```[a-zA-Z]*\s*/, "").sub(/```\s*$/, "")
      end
      # JSON noyé dans du texte : on isole le premier objet complet.
      if (start = cleaned.index('{')) && (finish = cleaned.rindex('}')) && start < finish
        cleaned = cleaned[start..finish]
      end
      cleaned
    end
  end
end
```

> **Mis à jour (revue 2026-11)** : l'assainissement vit dans `Core::JsonSanitizer` (partagé avec `JsonOutputParser`) et retient la structure ouverte EN PREMIER (`{` ou `[`) — un tableau d'objets `[{...}, {...}]` n'est plus tronqué en `{...},{...}`. En mode natif, les messages initiaux sont une copie (`to_messages.dup`) : la boucle de réparation ne modifie plus le prompt de l'appelant.
> **Fait** : `StructuredOutputRunnable(T).new(model, native: true)` délègue
> la contrainte à l'API via `with_response_format(ResponseFormat.for(T))`
> (OpenAI `json_schema`, Anthropic `output_config`) — prompt système
> conservé comme mode par défaut. T doit inclure `WithJsonSchema` (garde à
> la compilation sur `native`).
>
> **Fait (suite)** : le générateur produit directement le format strict
> (`json_schema(strict: true)`) — tous les champs requis, nilables et champs
> à défaut en union `type: [T, "null"]` (fidèle aux capacités de
> `from_json` : `nil` / défaut conservé), `additionalProperties: false`.
> `JsonSchemaStrictifier` reste pour les schémas bruts (idempotent sur les
> schémas déjà stricts).
>
> **Fait (outils stricts)** : `Tool#strict?` (drapeau par outil) —
> `TypedTool` génère alors le schéma strict ; OpenAI sérialise
> `function.strict` avec les unions (Structured Outputs), Anthropic
> `tools[].strict` avec la forme « à omission » produite par
> `JsonSchemaStrictifier.omission_form` (required partiel, sans unions —
> forme des exemples officiels du strict tool use).
>
> **Fait (réparation)** : `StructuredOutputRunnable(T).new(model,
> repair_attempts: 2)` — sur échec de parsing, la réponse fautive et
> l'erreur sont réinjectées au modèle (pattern OutputFixingParser) ;
> à l'épuisement, `OutputParserError` portant la cause. `0` désactive.

---

### 2.8 Pipeline RAG (Documents, Splitters, Embeddings, Stores)

> **Fait (filtres)** : `MetadataFilter = Hash(String, JSON::Any)` (ET
> d'égalité structurelle) — `similarity_search(query, k, filter:)` en
> PRÉ-filtrage (retour `[]` sans appel d'embedding si aucun candidat),
> top-k parmi les filtrés ; `as_retriever(k:, filter:)` propage le filtre
> dans les chaînes LCEL.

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

> **Mis à jour (revue 2026-11)** : `TextSplitter#keep_separator?` (défaut `true` pour `RecursiveCharacterTextSplitter` / `MarkdownTextSplitter`, `false` pour `CharacterTextSplitter`, comme LangChain.py) rattache le séparateur au segment suivant — un chunk Markdown commençant à un titre garde son `# ` ; la refusion se fait alors sans séparateur additionnel. `split_documents` dérive un id unique par chunk (`"<id>:<rang>"`) au lieu de dupliquer l'id du document.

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

#### Fichier : `src/langchain/rag/retrievers/vector_retriever.cr`
Exposition du magasin vectoriel en tant que `Runnable(String, Array(Core::Document))`, composable dans une chaîne LCEL de RAG :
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

### 2.9 Agents Autonomes & Middlewares

> **Fait (streaming)** : `ToolCallingAgent#run_stream` — événements
> `AgentStreamEvent` (`TextDelta`, `ToolCallRequested`, `ToolResult`,
> `Final`) au fil de l'eau ; `run` et `run_stream` partagent un
> `execute(..., streaming)` à sémantique strictement identique (re-binding
> des outils par exécution, mémoire différée au succès, middlewares,
> itérations max). `AgentExecutor#run_stream` délègue ; `Runnable#stream`
> LCEL reste le repli dégradé (les événements d'agent ne sont pas des
> `AIMessage`).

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
Boucle d'exécution ReAct autonome avec résolution récursive des appels d'outils. Accepte une `BaseChatHistory?` optionnelle (cf. §2.11) pour la continuité entre sessions :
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
      # Revue : les outils sont re-liés à chaque `run` (un outil enregistré
      # tardivement reste exposé au modèle).
      # Revue : un `tool_choice` contraignant (`required`, outil forcé) ne
      # vaut que pour le 1er tour — relâché ensuite en `auto` (flag
      # `disable_parallel_tool_use` conservé), sinon aucune réponse finale.
    end

    def run(user_prompt : String, system_prompt : String? = nil) : Core::AIMessage
      state = AgentState.new
      if sys = system_prompt
        state.messages << Core::SystemMessage.new(sys)
      end

      # Mémoire : contexte des tours précédents, puis enregistrement de ce tour
      if history = @history
        history.messages.each { |m| state.messages << m }
        history.add_message(Core::HumanMessage.new(user_prompt))
      end
      state.messages << Core::HumanMessage.new(user_prompt)

      loop do
        state.iteration += 1
        if state.iteration > state.max_iterations
          raise Errors::AgentMaxIterationsError.new("Nombre d'itérations maximum atteint (#{state.max_iterations})")
        end

        @middlewares.each(&.before_step(state))

        # Appel LLM avec transmission des outils (surcharge commodité Array(Message), cf. §2.4)
        ai_message = @model_with_tools.invoke(state.messages)
        state.messages << ai_message

        @middlewares.each(&.after_step(state, ai_message))

        # Si l'IA n'appelle pas d'outils, la réponse finale est prête
        unless ai_message.has_tool_calls?
          @history.try(&.add_message(ai_message))
          return ai_message
        end

        # Exécution des outils requis. `handle_tool_errors` (défaut) :
        # ToolExecutionError / ToolNotFoundError → ToolMessage d'erreur
        # (`status: Error` → Anthropic `tool_result.is_error`) renvoyé au
        # modèle (il se corrige) ; pannes d'infra propagées.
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

> **Implémenté** (`src/langchain/mcp/client.cr`, stdio) : handshake `initialize` → `notifications/initialized` ; appariement des réponses par `id` ; fiber de lecture UNIQUE alimentant un canal (après un `MCPTimeoutError`, la réponse tardive est ignorée — le client reste synchronisé) ; requêtes initiées par le serveur répondues (`ping` → `{}`, autres → `-32601`), jamais confondues avec la réponse attendue ; pagination `nextCursor` dans `list_tools` ; texte des résultats `isError` ; `close` sans verrou (débloque une requête en attente) puis `terminate` + `wait` du processus fils.

---

### 2.11 Mémoire de Conversation (Chat History)

> **Fait (persistance)** : `Memory::FileChatHistory.new(path, window: nil)` —
> source de vérité fichier JSON, réécriture COMPLÈTE atomique à chaque
> mutation (temporaire même répertoire + `File.rename`), mutex multi-fibers,
> fenêtre optionnelle (le fichier garde tout, `messages` expose les `window`
> derniers), `Errors::PersistenceError` sur fichier corrompu/illisible.
> Non-objectifs : SQLite/Redis (shards compagnons sur ce pattern),
> multi-sessions, JSONL append.
> **Mis à jour (revue 2026-11)** : `FileChatHistory` surcharge `add_messages`
> et `from_json` (UNE réécriture atomique ; échec → historique précédent
> intact, au lieu du `clear` + N `add_message` du contrat de base) ;
> `messages` retourne une copie lue sous verrou.

Module présent dans l'arborescence depuis la v1.0 du plan mais sans spécification ni livrable — la revue l'a réintégré au périmètre (Sprint 4). La persistance s'appuie sur la fabrique polymorphe `Message.parse` / `Array(Message).from_json` (§2.1).

#### Fichier : `src/langchain/memory/base_chat_history.cr`
```crystal
module LangChain::Memory
  abstract class BaseChatHistory
    abstract def messages : Array(Core::Message)
    abstract def add_message(message : Core::Message) : Nil
    abstract def clear : Nil

    def add_messages(msgs : Array(Core::Message)) : Nil
      msgs.each { |m| add_message(m) }
    end

    # Sérialisation pour persistance (fichier, Redis, ...)
    def to_json : String
      messages.to_json
    end

    # Chargement DANS cette instance (via la fabrique polymorphe, §2.1) —
    # `WindowBufferMemory` conserve ainsi sa fenêtre glissante au chargement.
    def from_json(json : String) : self
      parsed = Array(Core::Message).from_json(json)
      clear
      parsed.each { |message| add_message(message) }
      self
    end
  end
end
```

#### Fichier : `src/langchain/memory/in_memory_chat_history.cr`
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

#### Fichier : `src/langchain/memory/window_buffer_memory.cr`
Ne conserve que les `k` derniers échanges (contrôle du contexte et des coûts) :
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
> **Intégration agent** : `ToolCallingAgent` accepte une `BaseChatHistory?` optionnelle ; avant l'appel modèle, l'historique est prépendé aux messages de la session en cours.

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
    Mémoire de Conversation      :s4_2b, after s4_2, 1d
    MCP Client                   :s4_3, after s4_2b, 3d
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
  4. `src/langchain/core/message.cr` (avec fabrique polymorphe `Message.parse`)
  5. `src/langchain/core/prompt_value.cr`
  6. `src/langchain/core/prompts/prompt_template.cr`
  7. `src/langchain/core/prompts/chat_prompt_template.cr`
  8. `src/langchain/core/runnables/runnable.cr`, `chain.cr`, `lambda.cr`
  9. `src/langchain/core/output_parsers/string_parser.cr`, `json_parser.cr`
  10. `src/langchain/errors.cr`
  11. `.github/workflows/ci.yml` — **CI dès le Sprint 0** (`crystal spec` + `crystal tool format --check` à chaque push)
- **Critères d'Acceptation** :
  - `prompt | parser` compile et fonctionne (contrats typés sur `PromptValue`, cf. §2.3/§2.4). Performance : critère différé au benchmark du Sprint 5.
  - Substitution de variables **en passe unique** : une valeur contenant `{autre_var}` n'est pas re-substituée ; levée d'exception claire si variable déclarée absente.
  - Sérialisation JSON de tous les types de messages **et relecture polymorphe** : `Message.parse` et `Array(Message).from_json` restituent les bons sous-types (round-trip complet testé).

### Sprint 1 : Fournisseurs & Streaming SSE (Phase 1)
- **Objectif** : Connecter `langchain.cr` à de véritables APIs LLM (OpenAI, Ollama, Anthropic) avec support complet du streaming.
- **Livrables** :
  1. `src/langchain/providers/client_pool.cr` (vrai pool keep-alive, cf. §2.5)
  2. `src/langchain/providers/sse_reader.cr`
  3. `src/langchain/providers/openai_compatible/`
  4. `src/langchain/providers/openai/`
  5. `src/langchain/providers/ollama/`
  6. `src/langchain/providers/anthropic/`
- **Stratégie de test HTTP** : serveur HTTP stub local (stdlib `HTTP::Server`) pour ne pas dépendre d'un shard tiers en runtime ; le shard `webmock` reste autorisé en **dev-dependency** si le stub devient trop lourd à maintenir.
- **Critères d'Acceptation** :
  - `model.invoke(messages)` retourne un `AIMessage` conforme (contenu, `tool_calls`, `usage`).
  - `model.stream(messages) { |chunk| ... }` affiche les tokens en temps réel **et émet les `tool_call_chunks`** ; l'`AIMessage` final porte les tool-calls reconstitués (fusion par index, cf. §2.5).
  - Gestion gracieuse des codes 401 (Auth), 429 (Rate Limit) et 500+ : erreurs typées, **retry avec backoff exponentiel + jitter** respectant `Retry-After` (vérifié par stub qui échoue N fois puis réussit).
  - Réutilisation keep-alive vérifiée : N invocations successives consomment strictement moins de N connexions (compteur de connexions du stub).
  - `batch` sur 20 prompts avec `max_concurrency: 5` : ordre préservé, au plus 5 appels simultanés observés, une erreur propagée proprement à l'appelant.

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
  8. `src/langchain/rag/retrievers/vector_retriever.cr`
- **Critères d'Acceptation** :
  - Découpage avec respect de `chunk_size` et `chunk_overlap`.
  - Calcul de similarité cosinus exact et rapide (recherche top-K).
  - `VectorRetriever` composable en LCEL : `retriever | LambdaRunnable(...)` compile et retourne les documents pertinents.

### Sprint 4 : Agents Autonomes, Mémoire & MCP (Phase 4)
- **Objectif** : Assembler la boucle d'agent ReAct, la mémoire de conversation et l'interopérabilité Model Context Protocol.
- **Livrables** :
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
- **Critères d'Acceptation** :
  - L'agent résout un problème multi-étapes impliquant 2 outils successifs sans intervention humaine.
  - Arrêt forcé si `max_iterations` est dépassé.
  - `WindowBufferMemory` : ne conserve que les k derniers messages ; round-trip JSON complet via la fabrique polymorphe.
  - Un agent avec mémoire restitue le contexte d'un tour précédent (conversation en 2 appels `run`).

### Sprint 5 : Polissage, Documentation & Exemples (Phase 5)
- **Objectif** : Publier une version 0.1.0 prête pour la communauté.
- **Livrables** :
  1. 8 exemples exécutables dans `examples/`
  2. Documentation d'API complète générée par `crystal doc`
  3. Benchmarks chiffrés (le critère de performance différé du Sprint 0) : débit de `batch` (messages/s à concurrence fixée), latence premier-token du streaming, overhead LCEL vs appels directs — publiés dans `benchmarks/README.md`
  4. Vérification de la disponibilité du nom `langchain` sur le registre des shards (les points étant interdits, `langchain.cr` n'est pas un nom valide ; prévoir un alias de publication si collision)
- **Note** : la CI (`crystal spec` + `crystal tool format`) est en place dès le Sprint 0.

---

## 4. Gestion de la Concurrence, de la Mémoire & des Erreurs

### 4.1 Modèle de Concurrence Crystal (CSP)
- Tout appel réseau s'exécute dans une **Fiber**. Le thread principal n'est jamais bloqué.
- Le batching (`batch`, cf. §2.2) borne la concurrence via un canal de jetons (`max_concurrency`, défaut 5) et collecte les résultats dans un `Channel` avec préservation stricte de l'ordre d'origine des entrées. **Propagation d'erreurs** : une `invoke` défaillante n'interrompt ni les autres fibers ni l'appelant ; l'exception traverse le canal et est levée à l'issue du batch (première par index).
- Le streaming peut être consommé soit par block à clôture, soit via un `Channel(AIMessageChunk)` permettant un découplage producteur/consommateur.
- `RunnableConfig.timeout` est appliqué par les providers via un `select` avec `timeout` autour de l'appel réseau ; `tags` et `metadata` sont consommés par les middlewares d'agent (§2.9) à des fins de traçage. Ces trois champs étaient déclarés mais morts dans la v1.0 du plan — ils sont désormais raccordés.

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

### 4.3 Décisions issues de la revue de code (novembre 2026)

| Sujet | Décision |
|---|---|
| Erreurs de streaming | `ChunkChannel` (sous-classe de `Channel(AIMessageChunk)`) : l'erreur du producteur est relancée chez le consommateur en fin de flux ; un événement SSE `error` (Anthropic `{"type":"error"}`, OpenAI `{"error":…}`) lève l'erreur typée (`StreamErrors`, statut équivalent : 429 → `RateLimitError`, `overloaded_error` → 529). |
| Contrat de streaming | `BaseChatModel#stream(messages, config = nil, &)` : `config.timeout` appliqué au flux ; `AIMessage` final avec `usage` (OpenAI `stream_options.include_usage`, Anthropic `message_start`/`message_delta`). |
| Agents | `handle_tool_errors` (défaut) : erreurs corrigibles → `ToolMessage(status: Error)` ; `tool_choice` contraignant limité au 1er tour ; `RunnableConfig` propagée (modèle, `AgentState#config` pour les middlewares, `AgentExecutor#invoke`). |
| OpenAI | `temperature` / `max_tokens` envoyés seulement si définis ; `OpenAIChatModel` → `max_completion_tokens`. |
| Retries | `max_retries` = nombre de NOUVELLES tentatives (3 → 4 requêtes) ; attente plafonnée (`max_retry_delay`, 30 s). |
| Schémas | Clé `@[JSON::Field(key:)]`, champs `ignore`/`ignore_deserialize` omis, `items` récursif, enums → `string` + `enum`. |
| Sanitizer JSON | La structure ouverte en premier (`{` ou `[`) l'emporte (tableaux d'objets). |
| Prompts | `{{`/`}}` littéraux ; `MessagesPlaceholder` + `with_messages`/`with_history`. |
| Splitters | `keep_separator` (défaut `true` pour récursif/Markdown) ; ids de chunks `"<id>:<rang>"`. |
| MCP | Fiber de lecture unique (resynchronisation après timeout), requêtes serveur répondues (`ping`), pagination `nextCursor`, `close` sans verrou + `wait`. |
| Mémoire | `FileChatHistory#from_json`/`add_messages` en une écriture atomique ; `messages` copie lue sous verrou. |
| LCEL | Traçage sans coût hors callbacks (`inspect` paresseux) ; `batch` rejette `max_concurrency < 1`. |
| LCEL — streaming | Puits `Proc` (`stream_into` / `consume_into`) au lieu de blocs à `yield` : chaînes homogènes streamables ; `break` interdit dans `stream` LCEL. Le message agrégé d'une chaîne consommatrice garde `tool_calls` et `usage`. |
| LCEL — `Chain` | Maillons capturés en `Proc` typés à la construction (bug de dispatch virtuel de Crystal 1.18 sur ivars typées par module). |
| LCEL — repli | Un maillon aval sans sémantique delta reçoit la valeur COMPLÈTE de l'amont (deltas `String` concaténés), une fois ; un consommateur interrompu (exception) ferme le canal — producteur et connexion HTTP libérés. |
| Transport | Le chemin de `base_url` (`/v1`, `/api/v1`) préfixe chaque requête ; retries étendus à 408 et 529. |
| Robustesse | Erreur SSE en simple chaîne levée ; `AIMessage` vide omis côté Anthropic ; `tool_call` streamé sans `index`/`id` toléré, sans nom → `MalformedResponseError` ; arguments vides → `"{}"` ; `batch` à sortie nilable ; `repair_attempts` < 0 rejeté ; strictifier récursif sur `$defs`/`definitions`/`anyOf`/`oneOf`/`allOf`. |

---

## 5. Matrice de Recette & Suites de Tests

| Module | Fichier Spec | Scénarios Clés à Valider |
|---|---|---|
| **Messages** | `spec/core/messages_spec.cr` | Rôles, sérialisation JSON (nilables omis), instanciation `AIMessageChunk`, fusion de chunks (`+`), égalité structurelle, **round-trip polymorphe** (`Message.parse`, `Array(Message).from_json`). |
| **Prompts** | `spec/core/prompts_spec.cr` | Extraction de `{vars}`, levée d'exception sur variable manquante, rendu multi-rôles, **absence de ré-injection** (valeur contenant `{autre_var}`), rôle `Tool` rejeté explicitement, échappements `{{ }}`, `MessagesPlaceholder` (fourni, lié par `with_history`, optionnel, copie non liée). |
| **LCEL** | `spec/core/runnables_spec.cr` | Composition `a \| b \| c` (contrat `PromptValue`), propagation des configs, `batch` **borné** (`max_concurrency` respecté, `< 1` rejeté), ordre préservé, **exception propagée à l'appelant sans blocage**, erreurs de flux relancées chez le consommateur (`ChunkChannel`), traçage paresseux (`callbacks_spec`). |
| **SSE Reader** | `spec/providers/sse_reader_spec.cr` | Découpage des lignes, gestion de `data: [DONE]`, tolérance aux lignes vides. |
| **Fournisseurs** | `spec/providers/*_spec.cr` | Stub HTTP local, parsing de réponse réussie (contenu + `tool_calls` + `usage`), erreurs typées 401/429, **retry avec `Retry-After`** (plafonné), **streaming des tool-calls fusionnés**, usage et timeout en streaming, événements SSE `error`, `temperature`/`max_completion_tokens`, `is_error` Anthropic, embeddings défensifs, réutilisation keep-alive du pool. |
| **Tools** | `spec/core/tools_spec.cr` | Validité du schéma JSON généré (clé `JSON::Field(key:)`, `ignore`, `items`, enums, mode strict), mapping des paramètres JSON, exécution, erreurs internes à l'outil non imputées aux arguments. |
| **Splitters** | `spec/rag/text_splitters_spec.cr` | Découpage récursif avec préservation de l'overlap, non-dépassement de `chunk_size`, `keep_separator` (titres Markdown), ids de chunks uniques. |
| **Vector Store** | `spec/rag/in_memory_vector_store_spec.cr` | Vecteurs orthogonaux (score 0.0), identiques (score 1.0), tri par score descendant. |
| **Retriever** | `spec/rag/vector_retriever_spec.cr` | Composition LCEL `retriever \| lambda`, retour des `k` documents les plus pertinents. |
| **Agent** | `spec/agents/tool_calling_agent_spec.cr` | Boucle multi-tours, capture des `tool_calls`, injection des `ToolMessage`, arrêt sur réponse finale, `max_iterations`, `handle_tool_errors` (erreurs renvoyées au modèle, pannes d'infra propagées), `tool_choice` limité au 1er tour, propagation de `RunnableConfig`. |
| **Memory** | `spec/memory/chat_history_spec.cr` | Ajout de messages, fenêtrage glissant (`k`), `clear`, round-trip JSON via fabrique polymorphe, continuité de conversation sur 2 tours. |
| **Persistance** | `spec/memory/file_chat_history_spec.cr` | Écriture atomique, rechargement, fenêtre, `PersistenceError`, `add_messages`/`from_json` en une écriture (rollback sur échec), `messages` copie. |
| **MCP** | `spec/mcp/client_spec.cr` | Handshake, appariement par `id`, timeout puis resynchronisation, requêtes serveur (`ping`, `-32601`), pagination `nextCursor`, `isError`, `close` débloquant. |
