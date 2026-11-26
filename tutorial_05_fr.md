# Tutoriel 5 — Agent autonome ReAct avec Tool Calling

> **Objectif** : donner au modèle des outils à invoquer et le laisser boucler jusqu'à la réponse finale.
> **Fichier de référence** : [`examples/05_tool_calling_agent.cr`](examples/05_tool_calling_agent.cr)
> **Prérequis** : Tutoriels 1-4. Clé `OPENAI_API_KEY` pour l'exécution — la déclaration des outils est validée à la compilation.

```bash
export OPENAI_API_KEY=sk-...
crystal run examples/05_tool_calling_agent.cr
```

---

## 1. Les trois briques

1. **Un outil typé** (`TypedTool`) : le modèle voit son schéma JSON, l'appel
   arrive **déjà désérialisé** en struct Crystal.
2. **Un registre** (`ToolRegistry`) : collection d'outils + exécution sécurisée.
3. **L'agent** (`ToolCallingAgent`) : la boucle ReAct — le modèle demande un
   outil, l'agent l'exécute, renvoie le résultat, et recommence.

## 2. Déclarer un outil

```crystal
struct ConversionArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter amount : Float64
  getter from : String
  getter to : String
end

class CurrencyConverterTool < LangChain::Core::TypedTool(ConversionArgs)
  def name : String
    "convert_currency"
  end

  def description : String
    "Convertit un montant entre deux devises (EUR, USD, JPY, GBP)."
  end

  def execute(args : ConversionArgs) : String
    rate = case {args.from.upcase, args.to.upcase}
           when {"EUR", "USD"} then 1.08
           when {"USD", "EUR"} then 0.92
           else                     1.0
           end
    "#{(args.amount * rate).round(2)} #{args.to}"
  end
end
```

Le schéma transmis au modèle est **généré à la compilation** (tutoriel 4).
Côté exécution :

- arguments valides → `execute` reçoit un `ConversionArgs` ;
- JSON invalide ou champ manquant → `Errors::ToolExecutionError` (jamais
  d'exception de parsing qui fuit vers l'agent).

Dans un agent, ces erreurs **ne l'interrompent pas** : avec
`handle_tool_errors: true` (défaut), une `ToolExecutionError` (arguments
invalides, échec de l'outil, résultat MCP `isError`) ou une
`ToolNotFoundError` (outil halluciné — la liste des outils disponibles est
alors jointe) est renvoyée au modèle sous forme de `ToolMessage` marqué
`status: Error` (`tool_msg.error? == true` ; transmis à Anthropic en
`tool_result.is_error`), et il corrige son appel au tour suivant. Les pannes d'infrastructure (transport
MCP, timeouts, erreurs d'API) se propagent toujours ; `handle_tool_errors:
false` restaure la propagation de toutes les erreurs.

Pour un outil jetable sans struct : `LambdaTool.new("nom", "description") { |args_json| ... }`.

### Outils stricts (arguments garantis conformes au schéma)

Par défaut, le modèle *essaie* de respecter le schéma. En mode strict, le
fournisseur le **contraint** (constrained decoding) : arguments toujours
conformes, nom d'outil toujours valide :

```crystal
# classe : drapeau mutable
tool = CurrencyConverterTool.new
tool.strict = true

# DSL : paramètre nommé
tool = LangChain::Core::TypedLambdaTool(ConversionArgs).new(
  "convert", "Convertisseur", strict: true) { |args| "..." }
```

La bibliothèque adapte le schéma à chaque fournisseur : OpenAI reçoit
`function.strict` avec la forme Structured Outputs (tout requis, nilables
en union `["T", "null"]`), Anthropic reçoit `strict: true` avec la forme à
omission (champs optionnels par clé absente). Pour un `LambdaTool` au
schéma brut, la conformité au sous-ensemble supporté vous incombe.

## 3. Assembler l'agent

```crystal
tools = LangChain::Core::ToolRegistry.new
tools.register(CurrencyConverterTool.new)

memory = LangChain::Memory::WindowBufferMemory.new(k: 6)

agent = LangChain::Agents::ToolCallingAgent.new(
  model: LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini", api_key: key),
  tools: tools,
  history: memory,
)
```

### Persister la conversation entre les redémarrages

Remplacez la mémoire volatile par `FileChatHistory` : chaque message est
persisté immédiatement (écriture atomique — un crash ne corrompt jamais le
fichier précédent), et le constructeur recharge l'historique s'il existe :

```crystal
memory = LangChain::Memory::FileChatHistory.new("conversation.json")
# variante : le fichier garde TOUT, le contexte n'expose que les 20 derniers
memory = LangChain::Memory::FileChatHistory.new("conversation.json", window: 20)
```

Le fichier garde l'historique complet (source de vérité) ; un fichier
corrompu lève une `Errors::PersistenceError` explicite — aucune perte
silencieuse. `add_messages` et `from_json` (import d'une conversation)
s'écrivent en UNE réécriture atomique — un échec laisse l'historique
précédent intact ; `messages` retourne une copie.

### Forcer le comportement d'appel (`tool_choice`)

Par défaut le modèle décide seul d'appeler un outil. `tool_choice` contraint
cette décision :

```crystal
# le modèle DOIT appeler un outil (pas de réponse en texte brut)
agent = LangChain::Agents::ToolCallingAgent.new(
  model: model, tools: tools,
  tool_choice: LangChain::Core::ToolChoice.required,
)

# un outil précis est forcé
agent = LangChain::Agents::ToolCallingAgent.new(
  model: model, tools: tools,
  tool_choice: LangChain::Core::ToolChoice.tool("convert_currency"),
)
```

Dans un agent, un choix contraignant (`required`, outil forcé) ne
s'applique qu'au **premier tour** : les tours suivants repassent en `auto`
(en conservant `disable_parallel_tool_use`), sans quoi le modèle ne
pourrait jamais formuler sa réponse finale. `auto` s'applique à tous les
tours.

Sans agent, directement sur le modèle (retourne une copie liée) :

```crystal
bound = model.bind_tools(tools, LangChain::Core::ToolChoice.auto)
```

Pour borner chaque tour à **un seul appel d'outil** (utile quand les outils
ont des effets de bord non idempotents) :

```crystal
LangChain::Core::ToolChoice.auto(disable_parallel_tool_use: true)
```

Le mapping par fournisseur est géré par la bibliothèque (`required` devient
`"required"` chez OpenAI, `{"type": "any"}` chez Anthropic, etc.). Un outil
forcé absent du registre lève un `ArgumentError` dès l'appel — pas d'erreur
400 opaque de l'API.

## 4. La boucle ReAct

```crystal
reponse = agent.run("Combien font 150 EUR en USD ?")
puts reponse.content
```

Déroulé interne :

```
┌─ itération 1 : le modèle → AIMessage(tool_calls: [convert_currency(150, EUR, USD)])
│                l'agent exécute l'outil → ToolMessage("162.0 USD")
├─ itération 2 : le modèle voit le résultat → AIMessage("150 EUR équivaut à 162 USD")
└─ plus de tool_calls → réponse finale retournée
```

Garde-fous :

- **`max_iterations`** (défaut 15) : au-delà, `Errors::AgentMaxIterationsError` —
  un agent qui boucle ne tourne pas indéfiniment ;
- **`history`** : la `WindowBufferMemory` ne conserve que les `k` derniers
  messages — le contexte de la conversation persiste entre deux `run` sans
  exploser la fenêtre de tokens.

```crystal
agent.run("Et en JPY ?")   # le modèle se souvient du montant précédent
```

## 5. Middlewares : intercepter chaque étape

```crystal
class TraceMiddleware < LangChain::Agents::AgentMiddleware
  def before_step(state : LangChain::Agents::AgentState)
    puts "[itération #{state.iteration}] #{state.messages.size} messages"
  end

  def after_step(state : LangChain::Agents::AgentState, step : LangChain::Core::Message)
    # journalisation, garde-fous métier, mesure de latence...
  end
end

agent = LangChain::Agents::ToolCallingAgent.new(
  model: model, tools: tools,
  middlewares: [TraceMiddleware.new] of LangChain::Agents::AgentMiddleware,
  history: memory,
)
```

La `RunnableConfig` du run est exposée aux middlewares via `state.config`
(`tags`, `metadata` pour le traçage) et transmise à chaque appel du modèle
(`timeout`) : `agent.run("...", config: config)`,
`agent.run_stream("...", config: config) { ... }`, ou
`executor.invoke("...", config)` en LCEL.

## 6. Agent en chaîne LCEL

`AgentExecutor` enveloppe l'agent en `Runnable(String, AIMessage)` :

```crystal
executor = LangChain::Agents::AgentExecutor.new(agent, system_prompt: "Sois factuel")
chaine = LangChain::Core::LambdaRunnable(String, String).new(&.upcase) | ...
```

## 7. Streamer la boucle ReAct

`run_stream` livre l'exécution de l'agent au fil de l'eau via des
`AgentStreamEvent` :

```crystal
events = [] of LangChain::Agents::AgentStreamEvent
final = agent.run_stream("Combien font 150 EUR en USD ?") do |event|
  case event.kind
  when .text_delta?         then print event.delta            # tokens du modèle
  when .tool_call_requested? then puts "→ outil : #{event.tool_call.not_nil!.name}"
  when .tool_result?        then puts "  = #{event.tool_result}"
  when .final?              then puts "✓ #{event.final_message.not_nil!.content}"
  end
end
```

Déroulé des événements pour un tour à deux étapes : deltas de texte
(« Je cherche... »), `ToolCallRequested`, `ToolResult`, deltas de la
réponse finale, puis `Final` avec l'`AIMessage` complète (aussi valeur de
retour). La mémoire, les middlewares et les garde-fous (itérations max)
se comportent exactement comme avec `run`. Une erreur d'outil renvoyée au
modèle est émise comme `ToolResult` avec `event.tool_error? == true` ; une
erreur propagée (`AgentMaxIterationsError`, erreur d'API...) laisse valides
les événements déjà émis. `AgentExecutor#run_stream` délègue
à l'agent.

**Précédent** : [Tutoriel 4](tutorial_04_fr.md) · **Suivant** : [Tutoriel 6 — Ollama local](tutorial_06_fr.md)
