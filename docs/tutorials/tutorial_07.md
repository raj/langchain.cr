# Tutorial 7 — Full RAG pipeline (in-memory)

> **Goal**: make the model answer from **your** documents.
> **Reference file**: [`examples/07_rag_in_memory.cr`](../../examples/07_rag_in_memory.cr)
> **Prerequisites**: Tutorials 3 and 6. **The example runs offline** (dummy embeddings included).

```bash
crystal run examples/07_rag_in_memory.cr
```

---

## 1. The five RAG steps

```
Raw document
   │ ① TextSplitter        splits into bounded-size chunks
   ▼
Array(Core::Document)
   │ ② Embeddings          text → vector
   ▼
③ InMemoryVectorStore      indexing (cosine similarity)
   │ ④ VectorRetriever     query → top-K documents
   ▼
⑤ LCEL chain               context injected into the model's prompt
```

## 2. Splitting the corpus

```crystal
splitter = LangChain::RAG::RecursiveCharacterTextSplitter.new(
  chunk_size: 120,     # max chunk size (characters)
  chunk_overlap: 20    # overlap between consecutive chunks
)
chunks = splitter.split_text(document_text)
docs = chunks.map { |content| LangChain::Core::Document.new(content) }
```

The recursive splitter tries separators in order
`["\n\n", "\n", " ", ""]`: it prefers cutting between paragraphs, then
between lines, then between words — breaking a word is the last resort.
Metadata is preserved per chunk via `split_documents`.

Separators are **kept** at the start of the chunk that follows them
(`keep_separator: true` by default, like LangChain.py): a chunk starting at
a Markdown heading keeps its `# `. An identified document (`Document#id`)
yields chunks with unique ids `"<id>:<rank>"`.

Variants: `CharacterTextSplitter` (a single separator, default `"\n\n"`,
separator dropped by default) and `MarkdownTextSplitter` (preserves
headings and code blocks).

## 3. Indexing

```crystal
store = LangChain::RAG::InMemoryVectorStore.from_documents(docs, embeddings)
```

Any embeddings model implements `RAG::BaseEmbeddings` —
`OllamaEmbeddings` locally, `OpenAICompatibleEmbeddings` remotely, or a
home-made one for tests. Built-in providers split large lists into batches
(`batch_size:`, 128 by default), accept `max_retries:`, and raise
`Errors::MalformedResponseError` on an unexpected response (proxy,
mismatched vector count):

```crystal
class SimpleEmbeddings < LangChain::RAG::BaseEmbeddings
  def embed_documents(texts : Array(String)) : Array(Array(Float64))
    texts.map { |t| embed_query(t) }
  end

  def embed_query(text : String) : Array(Float64)
    [text.size.to_f64,
     text.downcase.count("crystal").to_f64 * 10.0,
     text.downcase.count("compiler").to_f64 * 10.0]
  end
end
```

## 4. Semantic search

```crystal
retriever = store.as_retriever(k: 2)
results = retriever.invoke("Crystal syntax and compiler")
results.each { |doc| puts doc.page_content }
```

`VectorRetriever` is a `Runnable(String, Array(Document))`: it pipes
directly at the head of an LCEL chain.

### Filtering by metadata

In multi-source RAG, restrict the search BEFORE similarity — an equality
filter (AND semantics, `JSON::Any` values):

```crystal
retriever = store.as_retriever(k: 2, filter: {
  "source" => JSON::Any.new("doc_b"),
})
```

Only documents whose metadata contains **all** the filter pairs become
candidates; top-k is selected among them, and if nothing matches, the
search returns `[]` **without even embedding the query** (no embedding
call billed).

## 5. The full RAG chain

The retriever provides the context, the prompt injects it, and the LCEL
chain (tutorial 3) concludes:

```crystal
question = "What are Crystal's strengths?"

docs = retriever.invoke(question)
prompt = LangChain::Core::PromptTemplate.from_template(
  "Answer using only this context:\n{context}\n\nQuestion: {question}"
)

answer = (prompt | model | LangChain::Core::StringOutputParser.new).invoke({
  "context" => docs.map(&.page_content).join("\n---\n"),
  "question" => question,
})
puts answer
```

For a fully piped assembly, `LambdaRunnable` bridges retriever → prompt:

```crystal
format_docs = LangChain::Core::LambdaRunnable(
  Array(LangChain::Core::Document), Hash(String, String)
).new do |docs|
  {"context" => docs.map(&.page_content).join("\n---\n")}
end
```

Combine with `ChatPromptTemplate` to also inject the question inside the
chain itself.

## 6. Expected output (offline)

```
== 1. Splitting the source text ==
3 chunks created with chunk_size=120 and chunk_overlap=20.

== 2. Indexing in the in-memory VectorStore ==
3 entries indexed.

== 3. Semantic search via the LCEL Retriever ==
[Excerpt 1]
Crystal is a general-purpose programming language...
```

## 7. Going further

- **`InMemoryVectorStore`**: exact cosine search — fine up to a few tens of
  thousands of vectors; persistent indexes (SQLite, pgvector) are future
  work for larger corpora.
- **Metadata**: `Document.new(content, {"source" => ...})` then filter at
  ingestion via `as_retriever(filter:)` — the pre-filtering happens before
  embedding (see §4).
- **`add_texts`** / `store.clear`: incremental indexing.

**Previous**: [Tutorial 6](tutorial_06.md) · **Next**: [Tutorial 8 — MCP](tutorial_08.md)
