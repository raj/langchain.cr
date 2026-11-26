module LangChain::RAG
  # Découpeur de texte fondé sur un séparateur unique fixe (défaut : `"\n\n"`).
  class CharacterTextSplitter < TextSplitter
    getter separator : String

    def initialize(
      @separator : String = "\n\n",
      chunk_size : Int32 = 1000,
      chunk_overlap : Int32 = 200,
      strip_whitespace : Bool = true,
      keep_separator : Bool = false,
    )
      super(chunk_size: chunk_size, chunk_overlap: chunk_overlap,
        strip_whitespace: strip_whitespace, keep_separator: keep_separator)
    end

    def split_text(text : String) : Array(String)
      merge_splits(split_on(text, @separator), merge_separator(@separator))
    end
  end
end
