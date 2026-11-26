# langchain.cr 🦜️🔗

Implémentation idiomatique, typée et ultra-performante de **LangChain** en langage [Crystal](https://crystal-lang.org).

`langchain.cr` permet de construire des applications alimentées par des LLMs, des pipelines LCEL composables, du RAG haute performance et des agents autonomes avec appel d'outils (*Tool Calling*).

Consultez le plan d'architecture général dans [migration.md](migration.md) et le blueprint technique détaillé dans [implementation.md](implementation.md).

## Points Clés

- **Concurrence native par Fibers & Channels (CSP)** : pas de schisme `async/await` ou `invoke`/`ainvoke`. Le code est lisible et synchrone en apparence, tout en étant 100% non-bloquant sous le capot.
- **Sérialisation Zero-Overhead** : propulsé par `JSON::Serializable` natif au compilateur (aucune dépendance lourde type Pydantic).
- **Pipelines LCEL Typés à la Compilation** : chaînage avec l'opérateur pipe `|` (`prompt | model | parser`) validé statiquement par le compilateur via `Runnable(Input, Output)`.
- **Streaming SSE fluide** : consommation ligne à ligne par blocs ou channels via `HTTP::Client`.
- **Génération déclarative d'outils** : macros pour produire les schémas JSON Schema compatibles OpenAI/Anthropic sans métaprogrammation complexe au runtime.

## Installation

1. Ajoutez la dépendance dans votre `shard.yml` :

   ```yaml
   dependencies:
     langchain:
       github: rajdeenoo/langchain.cr
   ```

2. Installez les shards :

   ```bash
   shards install
   ```

## Tutoriels / Tutorials

Parcourez le shard pas à pas — chaque tutoriel s'appuie sur un exemple exécutable de `examples/` :

| # | Sujet | Français | English |
|---|---|---|---|
| 1 | Dialogue simple / Simple chat | [tutorial_01_fr.md](tutorial_01_fr.md) | [tutorial_01_en.md](tutorial_01_en.md) |
| 2 | Streaming temps réel / Real-time streaming | [tutorial_02_fr.md](tutorial_02_fr.md) | [tutorial_02_en.md](tutorial_02_en.md) |
| 3 | Chaînes LCEL typées / Typed LCEL chains | [tutorial_03_fr.md](tutorial_03_fr.md) | [tutorial_03_en.md](tutorial_03_en.md) |
| 4 | Extraction structurée / Structured output | [tutorial_04_fr.md](tutorial_04_fr.md) | [tutorial_04_en.md](tutorial_04_en.md) |
| 5 | Agent ReAct & outils / ReAct agent & tools | [tutorial_05_fr.md](tutorial_05_fr.md) | [tutorial_05_en.md](tutorial_05_en.md) |
| 6 | Ollama local / Local Ollama | [tutorial_06_fr.md](tutorial_06_fr.md) | [tutorial_06_en.md](tutorial_06_en.md) |
| 7 | Pipeline RAG / RAG pipeline | [tutorial_07_fr.md](tutorial_07_fr.md) | [tutorial_07_en.md](tutorial_07_en.md) |
| 8 | Outils MCP / MCP tools | [tutorial_08_fr.md](tutorial_08_fr.md) | [tutorial_08_en.md](tutorial_08_en.md) |

## Démarrage rapide

### 1. Chaîne LCEL Typée

```crystal
require "langchain"

prompt = LangChain::Core::PromptTemplate.from_template("Traduis en anglais : {texte}")
model = LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini")
parser = LangChain::Core::StringOutputParser.new

chain = prompt | model | parser
puts chain.invoke({"texte" => "Bonjour le monde"})
```

### 2. Recherche Documentaire RAG In-Memory

```crystal
require "langchain"

docs = [
  LangChain::Core::Document.new("Crystal offre des performances C avec une syntaxe Ruby."),
  LangChain::Core::Document.new("LangChain permet de composer des chaînes et des agents."),
]

embeddings = LangChain::Providers::OpenAIEmbeddings.new
store = LangChain::RAG::InMemoryVectorStore.from_documents(docs, embeddings)
retriever = store.as_retriever(k: 1)

top_docs = retriever.invoke("syntaxe de Crystal")
puts top_docs.first.page_content
```

### 3. Agent Autonome ReAct (Tool Calling)

```crystal
require "langchain"

struct SearchArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema
  getter query : String
end

class SearchTool < LangChain::Core::TypedTool(SearchArgs)
  def name : String; "search"; end
  def description : String; "Recherche sur le web"; end
  def execute(args : SearchArgs) : String
    "Résultat pour \#{args.query} : Crystal 1.18 est disponible."
  end
end

tools = LangChain::Core::ToolRegistry.new
tools.register(SearchTool.new)

agent = LangChain::Agents::ToolCallingAgent.new(
  model: LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini"),
  tools: tools,
  history: LangChain::Memory::WindowBufferMemory.new(k: 5)
)

reponse = agent.run("Quelle est la dernière version de Crystal ?")
puts reponse.content
```

## Exemples & Benchmarks

- **Exemples exécutables** : découvrez les 8 exemples prêts à l'emploi dans [`examples/`](examples/).
- **Benchmarks chiffrés** : mesures de débit, latence et overhead publiées dans [`benchmarks/README.md`](benchmarks/README.md).

## Feuille de Route

Le projet suit la feuille de route détaillée dans [implementation.md](implementation.md) :
- [x] Initialisation du Shard & Spécifications architecturales
- [x] Phase 0 : Cœur & Contrats Typés (`Messages`, `Prompts`, `Runnable`, `Parsers`) — *44 specs*
- [x] Phase 1 : Modèles & Fournisseurs (`OpenAI`, `Ollama`, `Anthropic`, `ClientPool`, SSE) — *69 specs*
- [x] Phase 2 : Outils & Structured Output (`TypedTool`, `WithJsonSchema`, `ToolRegistry`) — *84 specs*
- [x] Phase 3 : RAG & Découpage Documentaire (`Splitters`, `Embeddings`, `InMemoryVectorStore`) — *109 specs*
- [x] Phase 4 : Agents Autonomes & Orchestration (`ToolCallingAgent`, boucle ReAct, Middlewares, MCP) — *123 specs*
- [x] Phase 5 : Documentation, Exemples (8 exemples) & Benchmarks chiffrés
- [x] `tool_choice` : politique d'appel d'outils (`auto`/`none`/`required`/outil forcé, `disable_parallel_tool_use`) sur OpenAI-compatible, Anthropic et les agents
- [x] `response_format` : JSON mode & sorties structurées natives (OpenAI `json_object`/`json_schema`, Anthropic `output_config`) + mode natif de `StructuredOutputRunnable`
- [x] outils stricts : drapeau `strict?` (constrained decoding — `function.strict` OpenAI, `tools[].strict` Anthropic), schémas adaptés par fournisseur (unions null / omission)
- [x] streaming LCEL composé : `chain.stream` — fast-path delta (`chunk_producer?`/`chunk_consumer?` par canal), repli dégradé universel, deltas `StringOutputParser`
- [x] streaming de la boucle ReAct : `agent.run_stream` + `AgentStreamEvent` (deltas, tool calls, résultats, final)
- [x] retry auto-réparateur : `StructuredOutputRunnable(model, repair_attempts:)` réinjecte réponse fautive + erreur de parsing au modèle
- [x] callbacks/tracing LCEL : `RunnableEvent` (Start/End/Error) + `CallbackHandler`/`Tracer`, arbre de spans par stade dans `Chain#invoke`
- [x] filtres metadata RAG : `MetadataFilter` (ET d'égalité), pré-filtrage avant embedding, `as_retriever(k:, filter:)`
- [x] persistance d'historique : `FileChatHistory` (JSON atomique, fenêtre optionnelle « fichier complet / vue fenêtrée », `PersistenceError`)
- [x] `MessagesPlaceholder` (historique dans un `ChatPromptTemplate`, `with_history`) et accolades littérales `{{ }}` dans les gabarits
- [x] robustesse : erreurs de streaming propagées au consommateur (`ChunkChannel`) et levées sur événement `error` SSE, erreurs d'outils renvoyées au modèle (`handle_tool_errors`, `ToolMessage#status`), `RunnableConfig` propagée au streaming et aux agents, `usage` en streaming
- [x] schémas fidèles à `JSON::Serializable` (`key:`, `ignore`), `items` des tableaux, enums ; splitters à séparateurs conservés (`keep_separator`)
- [x] client MCP : lecteur unique (resynchronisation après timeout), réponse aux requêtes serveur (`ping`), pagination `nextCursor`

## Licence

MIT
