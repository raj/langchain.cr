module LangChain::RAG
  # Filtre de métadonnées : toutes les paires clé→valeur doivent être
  # présentes et ÉGALES dans `document.metadata` (sémantique ET). Le
  # sous-ensemble commun portable vers tout backend (cf. `filter` de
  # LangChain.py). Pour un filtrage avancé, sous-classez le store.
  alias MetadataFilter = Hash(String, JSON::Any)

  # Contrat commun des magasins vectoriels (vector stores).
  # Stocke des documents avec leurs représentations vectorielles et
  # permet la recherche sémantique par similarité (k-NN).
  abstract class BaseVectorStore
    abstract def add_documents(docs : Array(Core::Document)) : Nil

    abstract def similarity_search(query : String, k : Int32 = 4,
                                   filter : MetadataFilter? = nil) : Array(Tuple(Core::Document, Float64))

    # Expose le magasin en tant que retriever composable LCEL.
    def as_retriever(k : Int32 = 4, filter : MetadataFilter? = nil) : VectorRetriever
      VectorRetriever.new(self, k: k, filter: filter)
    end
  end
end
