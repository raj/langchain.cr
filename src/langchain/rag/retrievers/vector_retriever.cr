module LangChain::RAG
  # Connecting the vector store to the LCEL engine:
  # implements `Runnable(String, Array(Document))` to fit naturally
  # at the head of a Retrieval Augmented Generation (RAG) chain.
  #
  # ```
  # retriever = store.as_retriever(k: 2)
  # chain = retriever | format_docs | prompt | model | parser
  # ```
  #
  # Optional metadata filter, built with `JSON::Any` values:
  # `{"source" => JSON::Any.new("doc_a")}` — only documents whose
  # metadata contains all the filter pairs are retained.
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
