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

## Démarrage rapide

```crystal
require "langchain"

# Chaîne LCEL typée, vérifiée à la compilation :
# les templates produisent des `PromptValue`, les modèles les consomment.
upcase = LangChain::Core::LambdaRunnable(LangChain::Core::AIMessage, String).new(&.content.upcase)

# Avec un fournisseur (Sprint 1) :
# model = LangChain::Providers::OpenAICompatibleChatModel.new("gpt-4o-mini")
# chain = prompt | model | upcase
# puts chain.invoke({"texte" => "un long article"})

# Messages polymorphes : sérialisation et relecture JSON complètes
msgs = [] of LangChain::Core::Message
msgs << LangChain::Core::SystemMessage.new("Tu es utile.")
msgs << LangChain::Core::HumanMessage.new("Bonjour")
reliquat = Array(LangChain::Core::Message).from_json(msgs.to_json) # round-trip
```

Lancez la suite de tests : `crystal spec`.

## Feuille de Route

Le projet suit la feuille de route définie dans [migration.md](migration.md) :
- [x] Initialisation du Shard & Spécifications architecturales
- [x] Phase 0 : Cœur & Contrats Typés (`Messages`, `Prompts`, `Runnable`, `Parsers`)
- [ ] Phase 1 : Modèles & Fournisseurs (`OpenAI`, `Ollama`, `Anthropic`)
- [ ] Phase 2 : Outils & Structured Output (`ToolRegistry`, Macros, JSON Schema)
- [ ] Phase 3 : RAG & Découpage Documentaire (`Splitters`, `Embeddings`, `InMemoryVectorStore`)
- [ ] Phase 4 : Agents Autonomes & Orchestration (`ToolCallingAgent`, boucle ReAct, Middlewares, MCP)
- [ ] Phase 5 : Documentation, Tests & Écosystème

## Licence

MIT
