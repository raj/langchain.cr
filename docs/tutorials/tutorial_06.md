# Tutorial 6 — Fully local models with Ollama

> **Goal**: run chat and embeddings on your own machine, with no API key.
> **Reference file**: [`examples/06_local_ollama.cr`](../../examples/06_local_ollama.cr)
> **Prerequisites**: [Ollama](https://ollama.com) installed and running.

```bash
ollama pull llama3.1            # chat model (~4.7 GB)
ollama pull nomic-embed-text    # embeddings model (~274 MB)
crystal run examples/06_local_ollama.cr
```

---

## 1. No key, no billing

```crystal
model = LangChain::Providers::OllamaChatModel.new("llama3.1")
```

By default, `OllamaChatModel` targets `http://localhost:11434/v1` — the
Ollama server's **OpenAI-compatible** endpoint. Concretely:

- same transport as remote providers (keep-alive pool, retries, streaming);
- a placeholder `Bearer ollama` token — Ollama requires nothing;
- **everything else works unchanged**: tutorials 1 to 5 run identically
  locally.

## 2. Local chat in an LCEL chain

```crystal
prompt = LangChain::Core::PromptTemplate.from_template(
  "Give 3 good reasons to learn {subject}:"
)
chain = prompt | model | LangChain::Core::StringOutputParser.new

puts chain.invoke({"subject" => "the Crystal language"})
```

## 3. Local embeddings

```crystal
embeddings = LangChain::Providers::OllamaEmbeddings.new("nomic-embed-text")
vector = embeddings.embed_query("fiber-based concurrency")
# => [0.013, -0.27, 0.11, ...]  (768 dimensions for nomic-embed-text)
```

- `embed_query(text)` — for the search query;
- `embed_documents(texts)` — to index a corpus (batched);
- optional `dimensions:` to truncate (nomic-embed-text supports dimension
  reduction);
- combine with the vector store from [tutorial 7](tutorial_07.md).

If Ollama runs elsewhere: `OllamaChatModel.new("llama3.1",
base_url: "http://192.168.1.10:11434/v1")`.

## 4. When to choose Ollama?

| Criterion | Local Ollama | Remote API |
|---|---|---|
| Data privacy | ✔ nothing leaves your machine | ✖ |
| Cost | free | per token |
| Network latency | none | variable |
| Model quality | limited by RAM/GPU | frontier |
| Tool calling | recent models ✔ | ✔ |

Since the same code supports both, you can develop and test locally, then
switch to production by changing **one line**:

```crystal
model = LangChain::Providers::OllamaChatModel.new("llama3.1")
# …becomes in production:
model = LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini", api_key: ENV["OPENAI_API_KEY"])
```

**Previous**: [Tutorial 5](tutorial_05.md) · **Next**: [Tutorial 7 — RAG](tutorial_07.md)
