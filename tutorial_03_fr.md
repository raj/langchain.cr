# Tutoriel 3 — Chaînes LCEL typées (`prompt | model | parser`)

> **Objectif** : composer un pipeline vérifié **à la compilation**.
> **Fichier de référence** : [`examples/03_lcel_chain.cr`](examples/03_lcel_chain.cr)
> **Prérequis** : Tutoriels 1 et 2. Clé `OPENAI_API_KEY` pour l'exécution réseau — la validation de la chaîne, elle, est immédiate et hors ligne.

```bash
crystal run examples/03_lcel_chain.cr
```

---

## 1. L'idée du LCEL en Crystal

En Python, LangChain compose avec l'opérateur `|` sur des types laxistes.
En Crystal, chaque maillon est un `Runnable(Input, Output)` et l'opérateur `|`
ne compile **que si la sortie de gauche correspond exactement à l'entrée de
droite** :

```
Hash(String, String) ──▶ PromptValue ──▶ AIMessage ──▶ String
      PromptTemplate        (contrat)        Model       Parser
```

Une faute de frappe dans l'ordre des maillons est une **erreur de compilation**,
pas une erreur de production.

## 2. Le code, pas à pas

```crystal
prompt = LangChain::Core::PromptTemplate.from_template(
  "Traduis l'expression suivante en espagnol, italien et japonais : {expression}"
)

model = LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini", api_key: api_key)
parser = LangChain::Core::StringOutputParser.new

chain = prompt | model | parser
```

- **`PromptTemplate`** : les variables `{nom}` sont substituées en **passe
  unique** (une valeur contenant `{autre_var}` n'est jamais ré-injectée). Une
  variable déclarée absente lève un `ArgumentError` clair. Son contrat LCEL est
  `Runnable(Hash(String, String), PromptValue)`.
- **Le pivot `PromptValue`** : les templates produisent des sous-types
  (`StringPromptValue`, `ChatPromptValue`) mais exposent le type abstrait
  `PromptValue` — c'est ce contrat commun qui permet le pipe avec le modèle
  (les générics Crystal sont invariants, un sous-type précis casserait la
  composition).
- **`StringOutputParser`** : `Runnable(AIMessage, String)`, retourne
  `content` tel quel.

Invocation :

```crystal
result = chain.invoke({"expression" => "Bonjour tout le monde"})
```

L'entrée est le `Hash` du prompt — le typage de toute la chaîne découle de là.

## 3. Autres maillons utiles

| Maillon | Signature | Rôle |
|---|---|---|
| `ChatPromptTemplate` | `Hash → PromptValue` | gabarits multi-rôles (system/user/assistant) |
| `LambdaRunnable(I, O)` | quelconque | fonction libre : `LambdaRunnable(AIMessage, Int32).new(&.content.size)` |
| `JsonOutputParser(T)` | `AIMessage → T` | parse le contenu en JSON typé |
| `VectorRetriever` | `String → Array(Document)` | tête de chaîne RAG (tutoriel 7) |

```crystal
chat = LangChain::Core::ChatPromptTemplate.from_messages([
  {LangChain::Core::MessageRole::System, "Tu es un traducteur."},
  {LangChain::Core::MessageRole::User,   "{texte}"},
])
compte = LangChain::Core::LambdaRunnable(LangChain::Core::AIMessage, Int32).new(&.content.size)

longueur = chat | model | compte   # Hash → Int32, validé à la compilation
```

**Accolades littérales.** `{{` et `}}` produisent `{` et `}` (comme les
f-strings de LangChain.py) — pratique pour montrer un exemple JSON :
`"Réponds ainsi : {{\"ville\": \"{ville}\"}}"` n'a que `ville` pour variable.

**Historique dans un prompt (`MessagesPlaceholder`).** Un emplacement
réservé reçoit une liste de messages entre deux gabarits ; `with_history`
le lie à une mémoire relue à chaque appel — l'entrée de la chaîne reste un
simple `Hash(String, String)` :

```crystal
memoire = LangChain::Memory::InMemoryChatHistory.new
prompt = LangChain::Core::ChatPromptTemplate.from_messages([
  {LangChain::Core::MessageRole::System, "Tu es un assistant concis."},
  LangChain::Core::MessagesPlaceholder.new("history"),
  {LangChain::Core::MessageRole::User, "{question}"},
]).with_history("history", memoire)

chain = prompt | model | LangChain::Core::StringOutputParser.new
```

Sans source liée, passez les messages à l'appel
(`prompt.format_messages(vars, {"history" => messages})`) ou déclarez
l'emplacement `optional: true`.

## 4. Exécution en parallèle : `batch`

Tout `Runnable` hérite de `batch`, à concurrence **bornée** :

```crystal
resultats = chain.batch(
  [{"expression" => "Bonjour"}, {"expression" => "Merci"}, {"expression" => "Au revoir"}],
  LangChain::Core::RunnableConfig.new(max_concurrency: 3)
)
```

L'ordre des résultats suit l'ordre des entrées ; si un appel échoue, la
première exception (par index) est levée à l'issue du lot — sans jamais
bloquer ni tuer les autres appels. `max_concurrency` doit valoir au moins 1
(`ArgumentError` sinon).

## 5. Pour aller plus loin

- Les configs (`tags`, `metadata`, `max_concurrency`, `timeout`) se propagent
  le long de la chaîne via le second argument d'`invoke` — jusqu'au
  streaming des modèles et aux agents (`AgentExecutor`).
- Les chaînes se **streament** aussi : `chain.stream(input) { |token| ... }`
  livre les deltas du modèle au fil de l'eau quand la chaîne s'y prête
  (cf. tutoriel 2, §6). Le bloc est capturé : `break` y est interdit
  (utilisez `next`, ou levez une exception pour interrompre — le flux du
  modèle est alors libéré proprement). Un maillon placé APRÈS le parser
  (`... | parser | lambda`) reçoit le texte complet, une seule fois (comme
  `invoke`) : sa sortie n'arrive qu'en fin de flux.
- **Tracez une exécution** : passez des callbacks dans la config —
  `RunnableConfig.new(callbacks: [Tracer.new.as(Core::CallbackHandler)])`
  — chaque stade (modèle inclus) émet des événements Start/End/Error. Sans
  callbacks, le traçage ne coûte rien (les représentations des entrées et
  sorties ne sont calculées que s'il y a un consommateur).
- Essayez d'inverser deux maillons : `model | prompt` ne compile pas — c'est
  exactement le garde-fou recherché.

**Précédent** : [Tutoriel 2](tutorial_02_fr.md) · **Suivant** : [Tutoriel 4 — Structured Output](tutorial_04_fr.md)
