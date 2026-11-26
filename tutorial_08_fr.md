# Tutoriel 8 — Outils distants via MCP (Model Context Protocol)

> **Objectif** : brancher un agent sur des outils exposés par un serveur MCP externe (fichiers, SQLite, web...).
> **Fichier de référence** : [`examples/08_mcp_agent.cr`](examples/08_mcp_agent.cr)
> **Prérequis** : Tutoriel 5. Un serveur MCP conforme (ex. un des serveurs de référence `@modelcontextprotocol/*`).

---

## 1. Qu'est-ce que MCP ?

Le **Model Context Protocol** standardise l'exposition d'outils aux LLM :
un serveur (souvent un processus fils) déclare ses outils et les exécute sur
demande, en JSON-RPC 2.0 sur stdio. `langchain.cr` embarque un client MCP
complet :

- `MCP::Client.stdio(command, args)` — lance et pilote un serveur fils ;
- `MCP::Client.new(in_io, out_io)` — se branche sur n'importe quels flux
  (socket, mémoire, mock de test).

## 2. Découverte automatique des outils

```crystal
require "json"

# 1. Démarrer un serveur MCP (ici : accès au système de fichiers dans /tmp)
client = LangChain::MCP::Client.stdio(
  "npx", ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
)

# 2. Découverte : le serveur décrit ses outils, chaque outil devient un Core::Tool
mcp_tools = client.list_tools
puts "Outils découverts : #{mcp_tools.map(&.name).join(", ")}"
# => Outils découverts : list_directory, read_file, write_file, ...
```

Chaque outil distant est enveloppé par un `MCP::ToolAdapter` :

- `name` / `description` — repris de la définition du serveur ;
- `parameters_schema` — le `inputSchema` MCP, transmis tel quel au modèle ;
- `call` — sérialise les arguments, appelle `tools/call` sur le serveur, et
  retourne le texte du contenu de réponse (les erreurs distantes et
  `isError` sont converties en `Errors::ToolExecutionError` — dans un agent,
  elles sont renvoyées au modèle, cf. tutoriel 5 ; les pannes de transport
  `Errors::MCPError` se propagent).

## 3. Brancher sur un agent

```crystal
registry = LangChain::Core::ToolRegistry.new
mcp_tools.each { |tool| registry.register(tool) }

model = LangChain::Providers::OpenAIChatModel.new(
  "gpt-4o-mini", api_key: ENV["OPENAI_API_KEY"]
)
agent = LangChain::Agents::ToolCallingAgent.new(model: model, tools: registry)

# 4. L'agent résout seul : il choisit les outils, enchaîne les appels
reponse = agent.run("Liste les fichiers présents dans /tmp et résume leur contenu.")
puts reponse.content

# 5. Clôture propre des flux et du processus fils
client.close
```

L'agent n'a **aucune conscience** que les outils sont distants : la boucle
ReAct du tutoriel 5 fonctionne à l'identique, que les outils soient des
classes Crystal locales ou des outils MCP.

## 4. Sous le capot

- À la construction, le client effectue le handshake protocolaire
  (`initialize` → `notifications/initialized`) — les serveurs MCP refusent
  les requêtes avant cet échange ;
- les réponses sont appariées par `id` : les notifications serveur (logs,
  progression) et réponses tardives sont ignorées sans décaler les échanges ;
- chaque lecture est bornée par un timeout (`MCPTimeoutError` si le serveur
  reste muet, 60 s par défaut, configurable) ; une fiber de lecture UNIQUE
  alimente un canal, si bien qu'après un timeout la réponse tardive est
  simplement ignorée et le client reste synchronisé ;
- les requêtes émises par le serveur sont répondues : `ping` (keep-alive),
  « méthode introuvable » pour les capacités non annoncées (`roots/list`,
  `sampling/...`) — jamais confondues avec la réponse attendue ;
- `list_tools` suit la pagination (`nextCursor`) ;
- les requêtes JSON-RPC (`tools/list`, `tools/call`) partent avec un `id`
  incrémental atomique, protégées par un mutex (usage multi-fibers sûr) ;
- les définitions sont relues via `MCP::ToolDefinition` (mapping
  `inputSchema` → `input_schema`) ;
- `Client.close` ferme les flux, termine le processus fils et attend sa fin
  (pas de zombie) ; une requête en attente est débloquée (`MCPError`) —
  appelez-le toujours en fin de session.

## 5. Suggestions de serveurs MCP à essayer

| Serveur | Apporte à l'agent |
|---|---|
| `@modelcontextprotocol/server-filesystem` | lecture/écriture de fichiers |
| `@modelcontextprotocol/server-sqlite` | requêtes SQL sur une base |
| `@modelcontextprotocol/server-memory` | graphe de connaissances persistant |

⚠️ **Sécurité** : un agent MCP peut agir sur votre machine (fichiers, bases de
données). Limitez le périmètre (répertoire dédié, base jetable), et inspectez
la description des outils avant de les enregistrer. Les middlewares du
tutoriel 5 (`before_step`) permettent d'auditer chaque appel avant exécution.

**Précédent** : [Tutoriel 7](tutorial_07_fr.md) · **Retour au README** : [README.md](README.md)
