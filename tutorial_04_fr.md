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
| `Array(...)` | `array` | oui |
| `Int32?` (nilable) | type de base | non |
| `limit : Int32 = 5` (défaut) | type de base | non |
| struct imbriqué incluant `WithJsonSchema` | `object` récursif | — |

Les descriptions passent par l'annotation standard
`@[JSON::Field(description: "...")]` — elles guident le modèle.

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
3. `sanitize` retire les clôtures Markdown et isole le premier objet JSON
   complet ;
4. `CharacterProfile.from_json` instancie le struct — si la réponse est
   non conforme, une `Errors::OutputParserError` est levée (à capturer ou à
   faire retenter par un appelant).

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
