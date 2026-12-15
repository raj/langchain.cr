require "../src/langchain"

# Example 7: Full in-memory RAG (Retrieval-Augmented Generation) pipeline.

# Simple embeddings model for a standalone demo
class SimpleEmbeddings < LangChain::RAG::BaseEmbeddings
  def embed_documents(texts : Array(String)) : Array(Array(Float64))
    texts.map { |t| embed_query(t) }
  end

  def embed_query(text : String) : Array(Float64)
    # Simplified 3-dimensional learning vector
    [
      text.size.to_f64,
      text.downcase.count("crystal").to_f64 * 10.0,
      text.downcase.count("compiler").to_f64 * 10.0,
    ]
  end
end

puts "== 1. Splitting the source text =="
document_text = <<-TEXT
Crystal is a general-purpose programming language.
It offers syntax heavily inspired by Ruby, while being compiled to native machine code via LLVM.
Typing is static and checked at compile time, eliminating type errors at runtime.
Thanks to its lightweight fibers and CSP channels, Crystal provides excellent concurrency handling.
TEXT

splitter = LangChain::RAG::RecursiveCharacterTextSplitter.new(chunk_size: 120, chunk_overlap: 20)
chunks = splitter.split_text(document_text)
docs = chunks.map { |content| LangChain::Core::Document.new(content) }
puts "#{docs.size} chunks created with chunk_size=120 and chunk_overlap=20."

puts "\n== 2. Indexing in the in-memory VectorStore =="
embeddings = SimpleEmbeddings.new
store = LangChain::RAG::InMemoryVectorStore.from_documents(docs, embeddings)
puts "#{store.size} entries indexed."

puts "\n== 3. Semantic search via the LCEL Retriever =="
retriever = store.as_retriever(k: 2)
results = retriever.invoke("Crystal syntax and compiler")

results.each_with_index do |doc, i|
  puts "\n[Excerpt #{i + 1}]"
  puts doc.page_content
end
