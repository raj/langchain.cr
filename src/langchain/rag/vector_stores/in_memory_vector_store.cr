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
      return [] of Tuple(Core::Document, Float64) if @entries.empty? || k <= 0

      query_vec = @embeddings_model.embed_query(query)

      # k ≥ taille du store : tri complet, coût équivalent.
      if k >= @entries.size
        scored = @entries.map do |entry|
          {entry.document, MathUtils.cosine_similarity(query_vec, entry.embedding)}
        end
        return scored.sort_by { |_, score| -score }
      end

      # Sélection partielle top-k : liste triée bornée à k éléments,
      # sans tri complet O(n log n) du magasin entier (k << n).
      top = Array(Tuple(Core::Document, Float64)).new(k)
      @entries.each do |entry|
        score = MathUtils.cosine_similarity(query_vec, entry.embedding)
        if top.size < k
          insert_scored!(top, {entry.document, score})
        elsif score > top.last[1]
          top.pop
          insert_scored!(top, {entry.document, score})
        end
      end
      top
    end

    # Insertion maintenue triée par score décroissant.
    private def insert_scored!(top : Array(Tuple(Core::Document, Float64)),
                               candidate : Tuple(Core::Document, Float64)) : Nil
      position = top.index { |pair| pair[1] < candidate[1] } || top.size
      top.insert(position, candidate)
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
