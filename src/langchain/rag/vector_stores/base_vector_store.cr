module LangChain::RAG
  # Contrat commun des magasins vectoriels (vector stores).
  # Stocke des documents avec leurs représentations vectorielles et
  # permet la recherche sémantique par similarité (k-NN).
  abstract class BaseVectorStore
    abstract def add_documents(docs : Array(Core::Document)) : Nil
    abstract def similarity_search(query : String, k : Int32 = 4) : Array(Tuple(Core::Document, Float64))

    # Expose le magasin en tant que retriever composable LCEL.
    def as_retriever(k : Int32 = 4) : VectorRetriever
      VectorRetriever.new(self, k: k)
    end
  end
end
