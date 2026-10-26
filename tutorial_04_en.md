# Tutorial 4 — Type-safe structured extraction

> **Goal**: get a **real Crystal object** out of a model, not a hand-parsed string.
> **Reference file**: [`examples/04_structured_output.cr`](examples/04_structured_output.cr)
> **Prerequisites**: Tutorial 3. An `OPENAI_API_KEY` for the network call — schema generation works offline.

```bash
crystal run examples/04_structured_output.cr
```

---

## 1. The problem

An LLM answers in free text. Feeding an application requires extracting
fields — while surviving Markdown fences, JSON buried inside a sentence, and
missing fields. `langchain.cr` solves this with two building blocks:

1. **`WithJsonSchema`** — generates a JSON Schema **at compile time** from a
   Crystal struct (macro, zero runtime reflection);
2. **`StructuredOutputRunnable(T)`** — constrains and parses the model's
   response into that struct.

## 2. Declaring the target type

```crystal
struct CharacterProfile
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter name : String
  @[JSON::Field(description: "Approximate age in years")]
  getter age : Int32
  getter role : String
  getter skills : Array(String)
end
```

Generated schema mapping rules:

| Crystal type | JSON Schema type | Required? |
|---|---|---|
| `String` | `string` | yes |
| `Int32` | `integer` | yes |
| `Float64` | `number` | yes |
| `Bool` | `boolean` | yes |
| `Array(...)` | `array` | yes |
| `Int32?` (nilable) | base type | no |
| `limit : Int32 = 5` (default) | base type | no |
| nested struct including `WithJsonSchema` | recursive `object` | — |

Descriptions go through the standard
`@[JSON::Field(description: "...")]` annotation — they steer the model.

```crystal
CharacterProfile.json_schema.to_pretty_json
# => { "type": "object", "properties": { "name": {"type": "string"}, ... } }
```

## 3. Composing the extraction

```crystal
structured = LangChain::Core::StructuredOutputRunnable(CharacterProfile).new(model)
prompt = LangChain::Core::PromptTemplate.from_template(
  "Extract the information from this profile: {description}"
)
chain = prompt | structured

profile = chain.invoke({"description" => bio})
profile.name   # => "Gaspard"   — a real Crystal struct, not a Hash
profile.age    # => 42
```

What happens under the hood:

1. a system message demands a **strictly JSON** response;
2. the model answers (possibly wrapped in text or ` ```json ` fences);
3. `sanitize` strips Markdown fences and isolates the first complete JSON
   object;
4. `CharacterProfile.from_json` instantiates the struct — if the response is
   non-conforming, an `Errors::OutputParserError` is raised (catch it, or let
   a caller retry).

## 4. When JSON is already guaranteed: `JsonOutputParser(T)`

If you prefer a parser without a system prompt (the model is already
constrained elsewhere):

```crystal
parser = LangChain::Core::JsonOutputParser(WeatherReport).new
chain  = prompt | model | parser
```

## 5. Typical use cases

- Enriching records (CRM, catalog) from raw text;
- Classification with normalized fields (`category`, `confidence`);
- Preparing structured data to inject into tools (tutorial 5).

**Previous**: [Tutorial 3](tutorial_03_en.md) · **Next**: [Tutorial 5 — Agents & tools](tutorial_05_en.md)
