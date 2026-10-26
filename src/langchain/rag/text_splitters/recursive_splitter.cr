module LangChain::RAG
  # Découpeur récursif basé sur les caractères.
  # Explore la liste de séparateurs ordonnés (`["\n\n", "\n", " ", ""]`) pour maintenir
  # la cohérence sémantique des paragraphes et des phrases autant que possible.
  class RecursiveCharacterTextSplitter < TextSplitter
    getter separators : Array(String)

    def initialize(
      chunk_size : Int32 = 1000,
      chunk_overlap : Int32 = 200,
      @separators : Array(String) = ["\n\n", "\n", " ", ""],
      strip_whitespace : Bool = true,
    )
      super(chunk_size: chunk_size, chunk_overlap: chunk_overlap, strip_whitespace: strip_whitespace)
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

      splits = if separator.empty?
                 text.chars.map(&.to_s)
               else
                 text.split(separator)
               end

      good_splits = [] of String
      splits.each do |s|
        if s.size <= @chunk_size
          good_splits << s
        else
          if !good_splits.empty?
            merged = merge_splits(good_splits, separator)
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
        merged = merge_splits(good_splits, separator)
        final_chunks.concat(merged)
      end

      final_chunks
    end
  end
end
