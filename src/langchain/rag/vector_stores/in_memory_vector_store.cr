module LangChain::RAG
  # Magasin vectoriel en mémoire vive (in-memory).
  # Indexe les vecteurs d'apprentissage en mémoire et exécute une recherche
  # top-K par similarité cosinus native sans dépendance externe.
  class InMemoryVectorStore < BaseVectorStore
    struct Entry
      getter document : Core::Document
      getter embedding : Array(Float64)

      def initialize(@document : Core::Document, @embedding : Array(Float64))
      end
    end

    getter entries = Array(Entry).new
    getter embeddings_model : BaseEmbeddings

    def initialize(@embeddings_model : BaseEmbeddings)
    end

    def add_documents(docs : Array(Core::Document)) : Nil
      return if docs.empty?
      texts = docs.map(&.page_content)
      vectors = @embeddings_model.embed_documents(texts)

      docs.each_with_index do |doc, i|
        @entries << Entry.new(doc, vectors[i])
      end
    end

    def add_texts(texts : Array(String), metadatas : Array(Hash(String, JSON::Any))? = nil) : Nil
      return if texts.empty?
      docs = texts.map_with_index do |text, i|
        meta = metadatas ? metadatas[i] : Hash(String, JSON::Any).new
        Core::Document.new(text, meta)
      end
      add_documents(docs)
    end

    def similarity_search(query : String, k : Int32 = 4) : Array(Tuple(Core::Document, Float64))
      return [] of Tuple(Core::Document, Float64) if @entries.empty?

      query_vec = @embeddings_model.embed_query(query)

      scored = @entries.map do |entry|
        score = MathUtils.cosine_similarity(query_vec, entry.embedding)
        {entry.document, score}
      end

      scored.sort_by { |_, score| -score }.first(k)
    end

    def size : Int32
      @entries.size
    end

    def clear : Nil
      @entries.clear
    end

    def self.from_documents(docs : Array(Core::Document), embeddings_model : BaseEmbeddings) : self
      store = new(embeddings_model)
      store.add_documents(docs)
      store
    end

    def self.from_texts(
      texts : Array(String),
      embeddings_model : BaseEmbeddings,
      metadatas : Array(Hash(String, JSON::Any))? = nil,
    ) : self
      store = new(embeddings_model)
      store.add_texts(texts, metadatas)
      store
    end
  end
end
