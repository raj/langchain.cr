module LangChain::Core
  # Représentation atomique d'un contenu textuel annoté de métadonnées,
  # unité fondamentale du pipeline RAG (ingestion, découpage, stockage, recherche).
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
