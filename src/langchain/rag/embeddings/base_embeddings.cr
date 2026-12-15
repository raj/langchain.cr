module LangChain::RAG
  # Common contract for semantic embedding models.
  # Transforms text into embedding vectors (Array(Float64)).
  abstract class BaseEmbeddings
    # Embeds a list of documents (batch).
    abstract def embed_documents(texts : Array(String)) : Array(Array(Float64))

    # Embeds a single query (e.g. the user's question).
    abstract def embed_query(text : String) : Array(Float64)
  end
end
