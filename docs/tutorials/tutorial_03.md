# Tutorial 3 — Typed LCEL chains (`prompt | model | parser`)

> **Goal**: compose a pipeline verified **at compile time**.
> **Reference file**: [`examples/03_lcel_chain.cr`](../../examples/03_lcel_chain.cr)
> **Prerequisites**: Tutorials 1 and 2. An `OPENAI_API_KEY` for live calls — chain validation itself is immediate and offline.

```bash
crystal run examples/03_lcel_chain.cr
```

---

## 1. The LCEL idea, Crystal-style

In Python, LangChain composes with the `|` operator over loose types.
In Crystal, every link is a `Runnable(Input, Output)` and the `|` operator
only compiles **if the left-hand output exactly matches the right-hand
input**:

```
Hash(String, String) ──▶ PromptValue ──▶ AIMessage ──▶ String
      PromptTemplate        (contract)       Model       Parser
```

A mistake in link ordering is a **compile-time error**, not a production
incident.

## 2. The code, step by step

```crystal
prompt = LangChain::Core::PromptTemplate.from_template(
  "Translate the following expression into Spanish, Italian and Japanese: {expression}"
)

model = LangChain::Providers::OpenAIChatModel.new(
  "gpt-4o-mini",
  api_key: ENV["OPENAI_API_KEY"]? || "dummy"
)
parser = LangChain::Core::StringOutputParser.new

chain = prompt | model | parser
```

- **`PromptTemplate`**: `{name}` variables are substituted in a **single
  pass** (a value containing `{other_var}` is never re-substituted). A missing
  declared variable raises a clear `ArgumentError`. Its LCEL contract is
  `Runnable(Hash(String, String), PromptValue)`.
- **The `PromptValue` pivot**: templates produce subtypes
  (`StringPromptValue`, `ChatPromptValue`) but expose the abstract
  `PromptValue` type — this shared contract is what allows piping into the
  model (Crystal generics are invariant; a precise subtype would break
  composition).
- **`StringOutputParser`**: `Runnable(AIMessage, String)`, returns `content`
  as-is.

Invocation:

```crystal
result = chain.invoke({"expression" => "Hello everyone"})
```

The input is the prompt's `Hash` — the whole chain's typing flows from there.

## 3. Other useful links

| Link | Signature | Role |
|---|---|---|
| `ChatPromptTemplate` | `Hash → PromptValue` | multi-role templates (system/user/assistant) |
| `LambdaRunnable(I, O)` | any | free function: `LambdaRunnable(AIMessage, Int32).new(&.content.size)` |
| `JsonOutputParser(T)` | `AIMessage → T` | parses content as typed JSON |
| `VectorRetriever` | `String → Array(Document)` | head of a RAG chain (tutorial 7) |

```crystal
chat = LangChain::Core::ChatPromptTemplate.from_messages([
  {LangChain::Core::MessageRole::System, "You are a translator."},
  {LangChain::Core::MessageRole::User,   "{text}"},
])
counter = LangChain::Core::LambdaRunnable(LangChain::Core::AIMessage, Int32).new(&.content.size)

length = chat | model | counter   # Hash → Int32, verified at compile time
```

**Literal braces.** `{{` and `}}` render as `{` and `}` (like LangChain.py
f-strings) — handy for a JSON example:
`"Answer like this: {{\"city\": \"{city}\"}}"` only has `city` as a variable.

**History inside a prompt (`MessagesPlaceholder`).** A placeholder receives
a list of messages between two templates; `with_history` binds it to a
memory re-read on every call — the chain input stays a plain
`Hash(String, String)`:

```crystal
memory = LangChain::Memory::InMemoryChatHistory.new
prompt = LangChain::Core::ChatPromptTemplate.from_messages([
  {LangChain::Core::MessageRole::System, "You are a concise assistant."},
  LangChain::Core::MessagesPlaceholder.new("history"),
  {LangChain::Core::MessageRole::User, "{question}"},
]).with_history("history", memory)

chain = prompt | model | LangChain::Core::StringOutputParser.new
```

Without a bound source, pass the messages at call time
(`prompt.format_messages(vars, {"history" => messages})`) or declare the
placeholder `optional: true`.

## 4. Parallel execution: `batch`

Every `Runnable` inherits `batch`, with **bounded** concurrency:

```crystal
results = chain.batch(
  [{"expression" => "Hello"}, {"expression" => "Thanks"}, {"expression" => "Goodbye"}],
  LangChain::Core::RunnableConfig.new(max_concurrency: 3)
)
```

Results keep input order; if one call fails, the first exception (by index)
is raised once the whole batch completes — without ever blocking or killing
the other calls. `max_concurrency` must be at least 1 (`ArgumentError`
otherwise).

## 5. Going further

- Configs (`tags`, `metadata`, `max_concurrency`, `timeout`) propagate along
  the chain via `invoke`'s second argument — down to model streaming and
  agents (`AgentExecutor`).
- Chains can be **streamed** too: `chain.stream(input) { |token| ... }`
  delivers the model's deltas as they arrive when the chain allows it
  (see tutorial 2, §6). The block is captured: `break` is not allowed in it
  (use `next`, or raise an exception to stop — the model stream is then
  released cleanly). A link placed AFTER the parser (`... | parser |
  lambda`) receives the full text, once (like `invoke`): its output only
  arrives at the end of the stream.
- **Trace an execution**: pass callbacks in the config —
  `RunnableConfig.new(callbacks: [Tracer.new.as(Core::CallbackHandler)])`
  — every stage (model included) emits Start/End/Error events. Without
  callbacks, tracing costs nothing (input/output representations are only
  computed when there is a consumer).
- Try swapping two links: `model | prompt` does not compile — exactly the
  safety net you want.

**Previous**: [Tutorial 2](tutorial_02.md) · **Next**: [Tutorial 4 — Structured Output](tutorial_04.md)
