module LangChain::RAG
  # Raccordement du magasin vectoriel au moteur LCEL :
  # implémente `Runnable(String, Array(Document))` pour s'insérer naturellement
  # en tête d'une chaîne de Retrieval Augmented Generation (RAG).
  #
  # ```
  # retriever = store.as_retriever(k: 2)
  # chain = retriever | format_docs | prompt | model | parser
  # ```
  class VectorRetriever
    include Core::Runnable(String, Array(Core::Document))

    getter store : BaseVectorStore
    getter k : Int32

    def initialize(@store : BaseVectorStore, @k : Int32 = 4)
    end

    def invoke(input : String, config : Core::RunnableConfig? = nil) : Array(Core::Document)
      @store.similarity_search(input, k: @k).map(&.first)
    end
  end
end
