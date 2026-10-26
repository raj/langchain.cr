module LangChain::RAG
  # Classe de base pour tous les découpeurs de texte (text splitters).
  # Gère le découpage de documents (`Core::Document`) ou de chaînes brutes,
  # avec respect de `chunk_size` et `chunk_overlap`.
  abstract class TextSplitter
    getter chunk_size : Int32
    getter chunk_overlap : Int32
    getter? strip_whitespace : Bool

    def initialize(
      @chunk_size : Int32 = 1000,
      @chunk_overlap : Int32 = 200,
      @strip_whitespace : Bool = true,
    )
      if @chunk_overlap >= @chunk_size
        raise ArgumentError.new(
          "chunk_overlap (#{@chunk_overlap}) doit être strictement inférieur à chunk_size (#{@chunk_size})"
        )
      end
    end

    # Découpe une chaîne en liste de segments.
    abstract def split_text(text : String) : Array(String)

    # Découpe une liste de documents en préservant leurs métadonnées.
    def split_documents(docs : Array(Core::Document)) : Array(Core::Document)
      chunks = Array(Core::Document).new
      docs.each do |doc|
        split_text(doc.page_content).each do |chunk_text|
          chunks << Core::Document.new(chunk_text, doc.metadata.dup, id: doc.id)
        end
      end
      chunks
    end

    # Crée une liste de `Core::Document` à partir de textes bruts.
    def create_documents(
      texts : Array(String),
      metadatas : Array(Hash(String, JSON::Any))? = nil,
    ) : Array(Core::Document)
      docs = Array(Core::Document).new
      texts.each_with_index do |text, i|
        meta = metadatas ? metadatas[i] : Hash(String, JSON::Any).new
        split_text(text).each do |chunk_text|
          docs << Core::Document.new(chunk_text, meta.dup)
        end
      end
      docs
    end

    # Fusionne des petits segments élémentaires en morceaux d'au plus `chunk_size`
    # avec préservation d'un chevauchement (`chunk_overlap`).
    protected def merge_splits(splits : Array(String), separator : String) : Array(String)
      docs = [] of String
      current_doc = [] of String
      total = 0

      splits.each do |d|
        len = d.size
        sep_len = current_doc.empty? ? 0 : separator.size

        if total + sep_len + len > @chunk_size && !current_doc.empty?
          doc = current_doc.join(separator)
          doc = doc.strip if @strip_whitespace
          docs << doc unless doc.empty?

          while !current_doc.empty? && (total > @chunk_overlap || total + (current_doc.empty? ? 0 : separator.size) + len > @chunk_size)
            removed = current_doc.shift
            total -= removed.size
            total -= separator.size unless current_doc.empty?
          end
        end

        total += (current_doc.empty? ? 0 : separator.size) + len
        current_doc << d
      end

      if !current_doc.empty?
        doc = current_doc.join(separator)
        doc = doc.strip if @strip_whitespace
        docs << doc unless doc.empty?
      end

      docs
    end
  end
end
