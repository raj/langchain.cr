# Tutoriel 4 — Extraction structurée type-safe

> **Objectif** : obtenir un **vrai objet Crystal** en sortie de modèle, pas une chaîne à parser à la main.
> **Fichier de référence** : [`examples/04_structured_output.cr`](examples/04_structured_output.cr)
> **Prérequis** : Tutoriel 3. Clé `OPENAI_API_KEY` pour l'appel réseau — la génération de schéma fonctionne hors ligne.

```bash
crystal run examples/04_structured_output.cr
```

---

## 1. Le problème

Un LLM répond en texte libre. Pour alimenter une application, il faut extraire
des champs — et résister aux clôtures Markdown, au JSON noyé dans une phrase,
aux champs absents. `langchain.cr` résout tout cela avec deux briques :

1. **`WithJsonSchema`** — génère un JSON Schema **à la compilation** depuis un
   struct Crystal (macro, zéro réflexion runtime) ;
2. **`StructuredOutputRunnable(T)`** — force et parse la réponse du modèle
   vers ce struct.

## 2. Déclarer le type cible

```crystal
struct CharacterProfile
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter name : String
  @[JSON::Field(description: "Âge approximatif en années")]
  getter age : Int32
  getter role : String
  getter skills : Array(String)
end
```

Les règles de mapping du schéma généré :

| Type Crystal | Type JSON Schema | Requis ? |
|---|---|---|
| `String` | `string` | oui |
| `Int32` | `integer` | oui |
| `Float64` | `number` | oui |
| `Bool` | `boolean` | oui |
| `Array(T)` | `array` + `items` (schéma de `T`, récursif) | oui |
| enum (hors `@[Flags]`) | `string` + `enum` (noms en snake_case) | oui |
| `Int32?` (nilable) | type de base | non |
| `limit : Int32 = 5` (défaut) | type de base | non |
| struct imbriqué incluant `WithJsonSchema` | `object` récursif | — |
| `Hash(...)`, unions, autres | schéma libre | — |

Les descriptions passent par l'annotation standard
`@[JSON::Field(description: "...")]` — elles guident le modèle. Le schéma
reste fidèle à `JSON::Serializable` : la propriété porte la clé JSON
(`@[JSON::Field(key: "userName")]` → `userName`), et les champs
`ignore: true` / `ignore_deserialize: true` (jamais lus par `from_json`)
n'y figurent pas.

```crystal
CharacterProfile.json_schema.to_pretty_json
# => { "type": "object", "properties": { "name": {"type": "string"}, ... } }
```

## 3. Composer l'extraction

```crystal
structured = LangChain::Core::StructuredOutputRunnable(CharacterProfile).new(model)
prompt = LangChain::Core::PromptTemplate.from_template(
  "Extrais les informations de la fiche : {description}"
)
chain = prompt | structured

profile = chain.invoke({"description" => bio})
profile.name   # => "Gaspard"   — un vrai struct Crystal, pas un Hash
profile.age    # => 42
```

Ce qui se passe sous le capot :

1. un message système exige une réponse **strictement JSON** ;
2. le modèle répond (éventuellement encadré de texte ou de ` ```json `) ;
3. `sanitize` retire les clôtures Markdown et isole le fragment JSON — la
   structure ouverte en premier (`{` ou `[`) l'emporte : un tableau
   d'objets reste un tableau ;
4. `CharacterProfile.from_json` instancie le struct — si la réponse est
   non conforme, une `Errors::OutputParserError` est levée (à capturer ou à
   faire retenter par un appelant).

### Mode natif : JSON garanti par l'API

Le mode prompt fonctionne avec tous les modèles, mais repose sur la
coopération du modèle. Le mode **natif** délègue la contrainte à l'API
(constrained decoding : la réponse EST un JSON conforme au schéma, garanti) :

```crystal
structured = LangChain::Core::StructuredOutputRunnable(CharacterProfile).new(
  model, native: true
)
```

Sous le capot : `with_response_format(ResponseFormat.for(T))` envoie le
schéma généré par `WithJsonSchema` à l'API (Structured Outputs chez OpenAI,
`output_config` chez Anthropic) — plus de message système d'instruction, et
le parsing ne peut plus échouer sur du JSON malformé. Le type cible doit
inclure `WithJsonSchema` (vérifié à la compilation) et le modèle doit
supporter `with_response_format` (sinon `NotImplementedError`).

À noter : les APIs exigent des schémas stricts (`additionalProperties:
false`, tous les champs requis) — la bibliothèque transforme le schéma
automatiquement. L'optionnalité reste fidèle au type Crystal : un champ
nilable (`String?`) ou doté d'une valeur par défaut (`Int32 = 5`) est émis
en union `type: [T, "null"]` — le modèle peut répondre `null`, `from_json`
l'accepte (`nil` ou défaut conservé). Seuls les champs purs restent à type
concret obligatoire.

### Réparation automatique des réponses invalides

Si le parsing échoue malgré tout, l'échec n'est pas levé immédiatement :
la réponse fautive et l'erreur de parsing sont **réinjectées au modèle**
pour une nouvelle tentative (pattern « OutputFixingParser » de
LangChain.py) :

```crystal
structured = LangChain::Core::StructuredOutputRunnable(CharacterProfile).new(
  model, repair_attempts: 2   # 0 désactive (échec dès la première réponse)
)
```

À l'épuisement du budget, une `Errors::OutputParserError` est levée,
portant la cause du dernier échec.

Vous pouvez aussi contraindre le format directement sur le modèle :

```crystal
model.with_response_format(LangChain::Core::ResponseFormat.json_object)
model.with_response_format(LangChain::Core::ResponseFormat.for(CharacterProfile))
```

(`json_object` = JSON mode OpenAI — le mot « JSON » doit alors figurer dans
vos messages ; Anthropic ne supporte que la variante `json_schema`.)

## 4. Quand le JSON est déjà garanti : `JsonOutputParser(T)`

Si vous préférez un parseur sans prompt système (le modèle est déjà contraint
par ailleurs) :

```crystal
parser = LangChain::Core::JsonOutputParser(WeatherReport).new
chain  = prompt | model | parser
```

## 5. Cas d'usage types

- Enrichissement de fiches (CRM, catalogue) depuis du texte brut ;
- Classification avec champs normalisés (`category`, `confidence`) ;
- Préparation de données structurées injectées dans des outils (tutoriel 5).

**Précédent** : [Tutoriel 3](tutorial_03_fr.md) · **Suivant** : [Tutoriel 5 — Agents & outils](tutorial_05_fr.md)
