module LangChain::RAG
  # Raccordement du magasin vectoriel au moteur LCEL :
  # implémente `Runnable(String, Array(Document))` pour s'insérer naturellement
  # en tête d'une chaîne de Retrieval Augmented Generation (RAG).
  #
  # ```
  # retriever = store.as_retriever(k: 2)
  # chain = retriever | format_docs | prompt | model | parser
  # ```
  #
  # Filtre de métadonnées optionnel, construit avec des `JSON::Any` :
  # `{"source" => JSON::Any.new("doc_a")}` — seuls les documents dont les
  # métadonnées contiennent toutes les paires du filtre sont retenus.
  class VectorRetriever
    include Core::Runnable(String, Array(Core::Document))

    getter store : BaseVectorStore
    getter k : Int32
    getter filter : MetadataFilter?

    def initialize(@store : BaseVectorStore, @k : Int32 = 4, @filter : MetadataFilter? = nil)
    end

    def invoke(input : String, config : Core::RunnableConfig? = nil) : Array(Core::Document)
      @store.similarity_search(input, k: @k, filter: @filter).map(&.first)
    end
  end
end
