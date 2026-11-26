# Analyse Architecturale & Plan de Migration : `langchain` (Python) → `langchain.cr` (Crystal)

Ce document formalise l'analyse technique du dépôt officiel Python `langchain` (situé dans le workspace) et définit l'architecture cible, les choix idiomatiques et la feuille de route pour concevoir **`langchain.cr`**, un shard Crystal de référence pour l'écosystème d'orchestration IA et d'agents autonomes.

---

## 1. Audit & Constats du Projet Python (`langchain`)

### 1.1 Anatomie du Monorepo Python

L'inspection de `/home/raj/Documents/code/perso/langchain` révèle la refonte engagée par l'équipe LangChain vers sa version 1.x / modularisée :

```
langchain/
├── libs/
│   ├── core/               # langchain-core (v1.7.0) : Abstractions pures, interfaces, LCEL
│   ├── langchain_v1/       # langchain (v1.0+) : Orchestration moderne, agents stateful, MCP
│   ├── langchain/          # langchain_classic : Rétrocompatibilité legacy (chains v0, AgentExecutor v0)
│   ├── text-splitters/     # Découpage de documents (Recursive, Markdown, Code, HTML)
│   ├── partners/           # 15+ packages fournisseurs (openai, anthropic, ollama, deepseek, etc.)
│   └── standard-tests/     # Suite de tests de conformité inter-fournisseurs
```

### 1.2 Ce que LangChain a réussi (À préserver et transposer)

1. **Le Modèle de Données Universel des Messages** :
   - Hiérarchie claire : `SystemMessage`, `HumanMessage`, `AIMessage` (porteur des `tool_calls` et token usage), `ToolMessage` (résultat d'exécution d'un outil).
   - Support des blocs multimédias (texte, image, document) et des chunks de streaming (`AIMessageChunk`).
2. **LCEL (LangChain Expression Language)** :
   - Composition fonctionnelle via l'opérateur pipe `|` (`prompt | model | parser`).
   - Abstraction unifiée `Runnable` offrant une interface standardisée pour tous les maillons.
3. **Le Paradigme Tool Calling Moderne** :
   - Abandon des anciens parseurs de prompts par expressions régulières (ReAct textuel pur) au profit de l'invocation d'outils structurés (*Function / Tool Calling* natif des LLM).
4. **Architecture Découplée RAG** :
   - Séparation stricte : `Document` → `TextSplitter` → `Embeddings` → `VectorStore` → `Retriever`.

### 1.3 Dette Technique & Défauts de Design de la version Python (À éviter)

1. **La Dualité Asynchrone / Synchrone ("Function Coloring")** :
   - En Python, chaque composant doit implémenter deux variantes : `invoke`/`ainvoke`, `stream`/`astream`, `batch`/`abatch`. Cela double la surface d'API et complexifie la maintenance.
2. **Surcharge de Pydantic et Validation Runtime Coûteuse** :
   - Chaque passage de données subit des validations et conversions dynamiques Pydantic, dégradant la latence lors de flux de streaming intenses ou de RAG à haute fréquence.
3. **Complexité Excessive de `Runnable`** :
   - `langchain_core/runnables/base.py` dépasse 240 Ko et contient des dizaines de classes internes complexes (binding, fallbacks, retry, mapping, router, traceurs) souvent difficiles à déboguer.
4. **Fragmentation Extrême des Dépendances** :
   - La dispersion en plus de 20 paquets PyPI autonomes complique les versions pour les utilisateurs finaux.
5. **Code Legacy volumineux (`langchain_classic`)** :
   - Des dizaines de vieilles chaînes monolithiques (`RetrievalQA`, `LLMChain`, `ConversationChain`) ont été remplacées par de simples compositions LCEL et ne doivent **pas** être portées.

---

## 2. Décisions de Design & Bonnes Pratiques Crystal

### 2.1 Les Piliers Idiomatiques de `langchain.cr`

| Pilier | Réalité Python | Solution Idiomatique Crystal (`langchain.cr`) |
|---|---|---|
| **Concurrence** | Schisme `asyncio` (`async def` vs `def`) | **Fibers + Channels natifs (CSP)** : Code à syntaxe synchrone, mais E/S 100% non-bloquantes via l'event loop Crystal. Une seule méthode `invoke`. |
| **Typage & Données** | Pydantic v2 (runtime validation) | **Typage statique strict + `JSON::Serializable`** : Zéro coût d'exécution pour la validation, vérification dès la compilation. |
| **LCEL** | Opérateur `__or__` avec typage `Any` laxiste | **Génériques stricts `Runnable(Input, Output)`** : `A | B` ne compile que si le type de sortie de A correspond au type d'entrée de B. |
| **Streaming** | Générateurs asynchrones (`AsyncIterator`) | **Blocs itérateurs ou Channels Crystal** : `model.stream(prompt) { \|chunk\| ... }` ou retour d'un `Channel(AIMessageChunk)`. |
| **Outils (Tools)** | Schémas inspectés par réflexion dynamique | **Macros Crystal compile-time** : Génération automatique du JSON Schema conforme OpenAI/Anthropic à partir des types de structs/méthodes. |
| **Packaging** | Éparpillement en dizaines de repos | **Shard unique modulaire** avec sous-espaces de noms propres et inclusion sélective (`require "langchain/providers/openai"`). |

### 2.2 Zéro Dépendance Inutile

Crystal dispose d'une bibliothèque standard remarquable (`http/client`, `json`, `yaml`, `uri`, `log`, `spec`, `fiber`). `langchain.cr` s'appuiera prioritairement sur la stdlib sans introduire de shards superflus.

---

## 3. Matrice de Mapping Technique

### 3.1 Abstractions Fondamentales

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

### 3.2 Modèles de Messages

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
      getter arguments : String # Format JSON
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

### 3.3 LCEL Typé en Crystal : `Runnable(Input, Output)`

En Crystal, le pattern LCEL est modélisé de façon robuste avec les types génériques :

```crystal
module LangChain
  module Runnable(Input, Output)
    abstract def invoke(input : Input, config : Config? = nil) : Output

    # Exécution en lot concurrente via Fibers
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

    # Composition de pipeline : `self | next_runnable`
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
> Si l'on tente de lier un `PromptTemplate` produisant un `Array(Message)` à un `StringParser` attendant une `String`, le compilateur Crystal lève une erreur de compilation claire indiquant le type mismatch, éliminant tout crash à l'exécution.

### 3.4 DSL de Déclaration d'Outils (Tools) via Macros

Au lieu d'analyser les docstrings Python par regex, Crystal permet d'extraire la signature à la compilation :

```crystal
abstract class LangChain::Tool
  abstract def name : String
  abstract def description : String
  abstract def parameters_schema : JSON::Any
  abstract def call(args_json : String) : String
end

# Exemple d'implémentation par macro :
class WeatherTool < LangChain::Tool
  def name : String
    "get_weather"
  end

  def description : String
    "Get current weather information for a specified location."
  end

  # Schéma généré automatiquement ou décrit de manière typée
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

  # Arguments désérialisés dans un struct typé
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

## 4. Structure de Projet Cible (`langchain.cr`)

Le shard respectera l'arborescence standard Crystal :

```
langchain.cr/
├── shard.yml
├── LICENSE
├── README.md
├── src/
│   ├── langchain.cr                          # Point d'entrée principal
│   ├── langchain/
│   │   ├── version.cr
│   │   ├── errors.cr                         # Hiérarchie d'exceptions typées
│   │   ├── core/                             # Équivalent langchain-core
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
│   │   ├── rag/                              # Découpage et recherche documentaire
│   │   │   ├── text_splitters/
│   │   │   │   ├── base_text_splitter.cr
│   │   │   │   ├── character_splitter.cr
│   │   │   │   ├── recursive_splitter.cr
│   │   │   │   └── markdown_splitter.cr
│   │   │   └── retrievers/
│   │   │       └── vector_store_retriever.cr
│   │   ├── providers/                        # Connecteurs LLM
│   │   │   ├── openai_compatible.cr          # Base réutilisable
│   │   │   ├── openai.cr                     # OpenAI Chat + Embeddings
│   │   │   ├── ollama.cr                     # Inférence locale
│   │   │   ├── anthropic.cr                  # Claude Messages API
│   │   │   ├── deepseek.cr
│   │   │   └── groq.cr
│   │   ├── agents/                           # Équivalent langchain_v1/agents
│   │   │   ├── state.cr
│   │   │   ├── middleware.cr
│   │   │   ├── tool_calling_agent.cr
│   │   │   └── agent_executor.cr
│   │   ├── memory/
│   │   │   ├── chat_message_history.cr
│   │   │   └── window_buffer_memory.cr
│   │   └── mcp/                              # Support Model Context Protocol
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

## 5. Spécifications Détaillées des Composants Clés

### 5.1 Gestion du Streaming via Server-Sent Events (SSE)

En Python, `httpx` gère le streaming avec des générateurs asynchrones complexes. En Crystal, la stdlib `HTTP::Client` permet de consommer le corps de réponse sous forme d'un flux continu ligne à ligne :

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

### 5.2 Structured Output sans Pydantic

Pour contraindre le modèle à retourner un schéma JSON strict et obtenir une instance typée en Crystal :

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
    # Configure le mode JSON Schema ou Tool Calling forcé vers le modèle
    ai_message = @model.invoke_with_schema(input, schema)
    T.from_json(ai_message.content)
  end
end
```

### 5.3 Moteur de RAG & Similarité Vectorielle Simple en Crystal

Le calcul de similarité cosinus s'implémente directement et sans dépendance C :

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

## 6. Feuille de Route & Plan de Migration par Phases

```mermaid
flowchart TD
    P0["Phase 0 : Cœur & Contrats Typés\n(Messages, Prompts, LCEL, Parsers)"]
    P1["Phase 1 : ChatModels & Fournisseurs\n(OpenAI-compatible, Ollama, Anthropic)"]
    P2["Phase 2 : Outils & Structured Output\n(ToolRegistry, Macros, JSON Schema)"]
    P3["Phase 3 : RAG & Découpage Documentaire\n(Splitters, Embeddings, InMemoryStore)"]
    P4["Phase 4 : Agents Autonomes & Orchestration\n(ToolCallingAgent, Middlewares, MCP)"]
    P5["Phase 5 : Outillage, Specs & Documentation\n(Specs WebMock, crystal doc, Exemples)"]

    P0 --> P1
    P1 --> P2
    P2 --> P3
    P3 --> P4
    P4 --> P5
```

### Phase 0 : Cœur & Contrats Typés (`langchain/core`)
- [ ] Initialiser le shard (`shard.yml`, structure `src/` et `spec/`).
- [ ] Implémenter les messages : `Message`, `SystemMessage`, `HumanMessage`, `AIMessage`, `ToolMessage`.
- [ ] Implémenter le streaming chunk : `AIMessageChunk`.
- [ ] Implémenter `PromptTemplate` et `ChatPromptTemplate` avec remplacement sûr de paramètres (`{variable}`).
- [ ] Implémenter le module générique `Runnable(Input, Output)` et la composition via l'opérateur `|`.
- [ ] Implémenter `StringOutputParser` et `JsonOutputParser`.
- [ ] Tests unitaires sur la sérialisation, la composition de chaînes et l'assemblage de prompts.

### Phase 1 : Abstraction LLM & Premiers Fournisseurs
- [ ] Définir la classe abstraite `BaseChatModel` (`invoke`, `stream`, `batch`).
- [ ] Implémenter `OpenAICompatibleChatModel` avec pool de connexions HTTP (`HTTP::Client`).
- [ ] Implémenter `Providers::OpenAI` (support modèles GPT, chat completions, streaming SSE).
- [ ] Implémenter `Providers::Ollama` (modèles locaux Llama 3, Mistral, Qwen sans clé API).
- [ ] Implémenter `Providers::Anthropic` (Messages API pour Claude 3.5 Sonnet).
- [ ] Implémenter la gestion d'erreurs d'API (`RateLimitError`, `AuthenticationError`, `InvalidRequestError`).
- [ ] Specs d'intégration mockées (`WebMock.cr`).

### Phase 2 : Système de Tools & Structured Output
- [ ] Définir la classe de base `Tool` et le registre d'outils `ToolRegistry`.
- [ ] Fournir des macros d'aide pour générer automatiquement le schéma JSON des paramètres.
- [ ] Intégrer les `tool_calls` dans `AIMessage` et supporter l'envoi de la liste d'outils aux LLM.
- [ ] Implémenter `with_structured_output(T)` avec désérialisation directe en structs Crystal.
- [ ] Tests unitaires sur l'invocation d'outils et le mapping JSON.

### Phase 3 : Text Splitters & RAG
- [ ] Définir la structure `Document` (texte, identifiant, métadonnées `Hash(String, JSON::Any)`).
- [ ] Implémenter `CharacterTextSplitter` et `RecursiveCharacterTextSplitter`.
- [ ] Implémenter `MarkdownTextSplitter` (respect des titres et blocs de code).
- [ ] Définir l'interface `BaseEmbeddings` et le connecteur `OpenAIEmbeddings`.
- [ ] Implémenter `InMemoryVectorStore` avec recherche par similarité cosinus (`similarity_search(query, k)`).
- [ ] Implémenter `VectorStoreRetriever` convertible en `Runnable` LCEL.

### Phase 4 : Agents Autonomes & Orchestration
- [ ] Implémenter l'état de l'agent : `AgentState` (historique des messages, variables de contexte).
- [ ] Implémenter `ToolCallingAgent` : boucle de décision ReAct (Appel LLM → Résolution des ToolCalls → Appel des fonctions → Réinjection des ToolMessages → Réponse finale).
- [ ] Implémenter les `Middlewares` d'agent (journalisation `Log`, limitation du nombre d'étapes `max_iterations`, garde-fous).
- [ ] Implémenter un client **MCP (Model Context Protocol)** pour charger dynamiquement les outils depuis des serveurs MCP.
- [ ] Support de la mémoire de conversation (`ChatMessageHistory`, `WindowBufferMemory`).

### Phase 5 : Stabilisation, Documentation & Écosystème
- [ ] Documentation générée via `crystal doc`.
- [ ] Série d'exemples pas-à-pas dans `examples/` :
  - CLI interactif avec streaming fluide.
  - Pipeline RAG indexant des fichiers Markdown locaux.
  - Agent autonome connecté à Ollama et des outils système locaux.
- [ ] Intégration continue (GitHub Actions : `crystal spec`, `crystal tool format`).

---

## 7. Pièges Spécifiques à Crystal & Règles d'Or

1. **Éviter le polymorphisme excessif basé sur `Object` ou `Union` trop large** :
   - En Crystal, les unions géantes (ex: `String | Int32 | Float64 | Array(Message) | ...`) nuisent aux performances et obscurcissent le code.
   - Utiliser des types génériques stricts (`Runnable(Input, Output)`) ou des structs dédiées.
2. **Gestion des allocations dans les flux de streaming** :
   - Les LLM émettent des centaines de micro-chunks en SSE. Éviter d'allouer de multiples strings intermédiaires : utiliser `String::Builder` ou streamer directement dans un `IO`.
3. **Timeouts et Connexions HTTP Longues** :
   - Les appels LLM (particulièrement avec du gros raisonnement ou des modèles locaux lents) peuvent prendre plusieurs dizaines de secondes.
   - Configurer explicitement `read_timeout` et `connect_timeout` sur `HTTP::Client` (ex: 120 secondes par défaut).
4. **Macros : Clarté avant Magie** :
   - Ne pas surcharger le code de macros opaques. Privilégier les méthodes et classes classiques; réserver les macros à la génération de schémas JSON Schema et à l'enregistrement déclaratif d'outils.
