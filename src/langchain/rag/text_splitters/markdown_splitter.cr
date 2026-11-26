module LangChain::RAG
  # Découpeur récursif optimisé pour les documents Markdown.
  # Préserve les titres (`#`, `##`, ...), les blocs de code (` ``` `) et les listes.
  class MarkdownTextSplitter < RecursiveCharacterTextSplitter
    MARKDOWN_SEPARATORS = [
      "\n# ",
      "\n## ",
      "\n### ",
      "\n#### ",
      "\n##### ",
      "\n###### ",
      "```\n",
      "\n\n",
      "\n",
      " ",
      "",
    ]

    def initialize(
      chunk_size : Int32 = 1000,
      chunk_overlap : Int32 = 200,
      separators : Array(String) = MARKDOWN_SEPARATORS,
      strip_whitespace : Bool = true,
      keep_separator : Bool = true,
    )
      super(
        chunk_size: chunk_size,
        chunk_overlap: chunk_overlap,
        separators: separators,
        strip_whitespace: strip_whitespace,
        keep_separator: keep_separator
      )
    end
  end
end
