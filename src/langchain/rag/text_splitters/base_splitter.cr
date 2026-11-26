module LangChain::RAG
  # Classe de base pour tous les découpeurs de texte (text splitters).
  # Gère le découpage de documents (`Core::Document`) ou de chaînes brutes,
  # avec respect de `chunk_size` et `chunk_overlap`.
  #
  # `keep_separator` (cf. LangChain.py) : le séparateur est CONSERVÉ en
  # tête du segment qui le suit au lieu d'être supprimé — indispensable
  # quand il porte du sens (`"\n# "` d'un titre Markdown : un chunk
  # commençant à un titre garde son `# `). Les segments sont alors
  # refusionnés sans séparateur additionnel.
  abstract class TextSplitter
    getter chunk_size : Int32
    getter chunk_overlap : Int32
    getter? strip_whitespace : Bool
    getter? keep_separator : Bool

    def initialize(
      @chunk_size : Int32 = 1000,
      @chunk_overlap : Int32 = 200,
      @strip_whitespace : Bool = true,
      @keep_separator : Bool = false,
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
    #
    # Identifiants : chaque chunk d'un document identifié reçoit un id
    # UNIQUE dérivé (`"<id>:<rang>"`) — un même id partagé par tous les
    # chunks ferait s'écraser les entrées d'un store indexé par id.
    def split_documents(docs : Array(Core::Document)) : Array(Core::Document)
      chunks = Array(Core::Document).new
      docs.each do |doc|
        split_text(doc.page_content).each_with_index do |chunk_text, rank|
          chunk_id = doc.id.try { |id| "#{id}:#{rank}" }
          chunks << Core::Document.new(chunk_text, doc.metadata.dup, id: chunk_id)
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

    # Découpe `text` sur `separator` (caractère par caractère si vide).
    # Avec `keep_separator`, le séparateur est rattaché au DÉBUT du segment
    # suivant. Les segments vides sont écartés.
    protected def split_on(text : String, separator : String) : Array(String)
      return text.chars.map(&.to_s) if separator.empty?
      parts = text.split(separator)
      if @keep_separator && parts.size > 1
        parts = [parts.first] + parts[1..].map { |part| separator + part }
      end
      parts.reject(&.empty?)
    end

    # Séparateur de refusion : vide si le séparateur est déjà conservé
    # dans les segments.
    protected def merge_separator(separator : String) : String
      @keep_separator ? "" : separator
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
