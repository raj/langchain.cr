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

## Tutoriels

Parcourez le shard pas à pas (chaque tutoriel s'appuie sur un exemple exécutable de `examples/`) :

1. [Dialogue simple avec un modèle de chat](tutorial_01.md)
2. [Streaming de tokens en temps réel](tutorial_02.md)
3. [Chaînes LCEL typées (`prompt | model | parser`)](tutorial_03.md)
4. [Extraction structurée type-safe](tutorial_04.md)
5. [Agent autonome ReAct avec Tool Calling](tutorial_05.md)
6. [Modèles 100 % locaux avec Ollama](tutorial_06.md)
7. [Pipeline RAG complet (in-memory)](tutorial_07.md)
8. [Outils distants via MCP (Model Context Protocol)](tutorial_08.md)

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

## Licence

MIT
