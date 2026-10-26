module LangChain::RAG
  # Découpeur de texte fondé sur un séparateur unique fixe (défaut : `"\n\n"`).
  class CharacterTextSplitter < TextSplitter
    getter separator : String

    def initialize(
      @separator : String = "\n\n",
      chunk_size : Int32 = 1000,
      chunk_overlap : Int32 = 200,
      strip_whitespace : Bool = true,
    )
      super(chunk_size: chunk_size, chunk_overlap: chunk_overlap, strip_whitespace: strip_whitespace)
    end

    def split_text(text : String) : Array(String)
      splits = if @separator.empty?
                 text.chars.map(&.to_s)
               else
                 text.split(@separator)
               end
      merge_splits(splits, @separator)
    end
  end
end
