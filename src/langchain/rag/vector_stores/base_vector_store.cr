module LangChain::RAG
  # Metadata filter: all key→value pairs must be
  # present and EQUAL in `document.metadata` (AND semantics). The
  # portable common subset towards any backend (cf. LangChain.py's
  # `filter`). For advanced filtering, subclass the store.
  alias MetadataFilter = Hash(String, JSON::Any)

  # Common contract for vector stores.
  # Stores documents with their vector representations and
  # enables semantic similarity search (k-NN).
  abstract class BaseVectorStore
    abstract def add_documents(docs : Array(Core::Document)) : Nil

    abstract def similarity_search(query : String, k : Int32 = 4,
                                   filter : MetadataFilter? = nil) : Array(Tuple(Core::Document, Float64))

    # Exposes the store as a composable LCEL retriever.
    def as_retriever(k : Int32 = 4, filter : MetadataFilter? = nil) : VectorRetriever
      VectorRetriever.new(self, k: k, filter: filter)
    end
  end
end
