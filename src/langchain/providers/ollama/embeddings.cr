module LangChain::Providers
  # Modèle d'embeddings Ollama local via l'endpoint compatible OpenAI `/v1`.
  # Modèle recommandé : `nomic-embed-text` ou `all-minilm`.
  #
  # ```
  # embeddings = OllamaEmbeddings.new("nomic-embed-text")
  # ```
  class OllamaEmbeddings < OpenAICompatibleEmbeddings
    def initialize(
      model : String = "nomic-embed-text",
      base_url : String = "http://localhost:11434/v1",
      api_key : String = "ollama",
      dimensions : Int32? = nil,
      timeout : Time::Span = 120.seconds,
    )
      super(
        model: model,
        api_key: api_key,
        base_url: base_url,
        dimensions: dimensions,
        timeout: timeout
      )
    end
  end
end
