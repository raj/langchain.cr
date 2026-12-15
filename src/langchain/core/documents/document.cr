module LangChain::Core
  # Atomic representation of textual content annotated with metadata,
  # the fundamental unit of the RAG pipeline (ingestion, splitting, storage, search).
  struct Document
    include JSON::Serializable

    getter id : String?
    getter page_content : String
    getter metadata : Hash(String, JSON::Any)

    def initialize(
      @page_content : String,
      @metadata : Hash(String, JSON::Any) = Hash(String, JSON::Any).new,
      @id : String? = nil,
    )
    end
  end
end
