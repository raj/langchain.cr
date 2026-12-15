module LangChain::RAG
  # Base class for all text splitters.
  # Handles splitting documents (`Core::Document`) or raw strings,
  # respecting `chunk_size` and `chunk_overlap`.
  #
  # `keep_separator` (cf. LangChain.py): the separator is KEPT at the
  # head of the segment that follows it instead of being removed — essential
  # when it carries meaning (`"\n# "` of a Markdown heading: a chunk
  # starting at a heading keeps its `# `). Segments are then
  # re-merged without an additional separator.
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
          "chunk_overlap (#{@chunk_overlap}) must be strictly less than chunk_size (#{@chunk_size})"
        )
      end
    end

    # Splits a string into a list of segments.
    abstract def split_text(text : String) : Array(String)

    # Splits a list of documents while preserving their metadata.
    #
    # Identifiers: each chunk of an identified document receives a UNIQUE
    # derived id (`"<id>:<rank>"`) — sharing a single id across all
    # chunks would cause entries in an id-indexed store to overwrite each other.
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

    # Creates a list of `Core::Document`s from raw texts.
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

    # Splits `text` on `separator` (character by character if empty).
    # With `keep_separator`, the separator is attached to the START of the
    # following segment. Empty segments are discarded.
    protected def split_on(text : String, separator : String) : Array(String)
      return text.chars.map(&.to_s) if separator.empty?
      parts = text.split(separator)
      if @keep_separator && parts.size > 1
        parts = [parts.first] + parts[1..].map { |part| separator + part }
      end
      parts.reject(&.empty?)
    end

    # Re-merge separator: empty if the separator is already kept
    # in the segments.
    protected def merge_separator(separator : String) : String
      @keep_separator ? "" : separator
    end

    # Merges small elementary segments into pieces of at most `chunk_size`
    # while preserving an overlap (`chunk_overlap`).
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
