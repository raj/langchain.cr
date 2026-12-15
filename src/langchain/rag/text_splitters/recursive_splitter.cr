module LangChain::RAG
  # Recursive character-based splitter.
  # Walks the ordered list of separators (`["\n\n", "\n", " ", ""]`) to maintain
  # the semantic coherence of paragraphs and sentences as much as possible.
  # Keeps separators by default (`keep_separator: true`, like
  # LangChain.py).
  class RecursiveCharacterTextSplitter < TextSplitter
    getter separators : Array(String)

    def initialize(
      chunk_size : Int32 = 1000,
      chunk_overlap : Int32 = 200,
      @separators : Array(String) = ["\n\n", "\n", " ", ""],
      strip_whitespace : Bool = true,
      keep_separator : Bool = true,
    )
      super(chunk_size: chunk_size, chunk_overlap: chunk_overlap,
        strip_whitespace: strip_whitespace, keep_separator: keep_separator)
    end

    def split_text(text : String) : Array(String)
      split_text_internal(text, @separators)
    end

    private def split_text_internal(text : String, separators : Array(String)) : Array(String)
      final_chunks = [] of String

      separator = separators.last
      new_separators = [] of String

      separators.each_with_index do |s, i|
        if s.empty? || text.includes?(s)
          separator = s
          new_separators = separators[(i + 1)..]
          break
        end
      end

      splits = split_on(text, separator)
      joiner = merge_separator(separator)

      good_splits = [] of String
      splits.each do |s|
        if s.size <= @chunk_size
          good_splits << s
        else
          if !good_splits.empty?
            merged = merge_splits(good_splits, joiner)
            final_chunks.concat(merged)
            good_splits.clear
          end
          if new_separators.empty?
            final_chunks << s
          else
            other_chunks = split_text_internal(s, new_separators)
            final_chunks.concat(other_chunks)
          end
        end
      end

      if !good_splits.empty?
        merged = merge_splits(good_splits, joiner)
        final_chunks.concat(merged)
      end

      final_chunks
    end
  end
end
