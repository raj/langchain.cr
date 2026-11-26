module LangChain::Providers
  # Modèle d'embeddings officiel OpenAI (endpoint par défaut `https://api.openai.com/v1`).
  # Modèle recommandé par défaut : `text-embedding-3-small`.
  #
  # ```
  # embeddings = OpenAIEmbeddings.new("text-embedding-3-small")
  # vectors = embeddings.embed_documents(["Bonjour", "Monde"])
  # ```
  class OpenAIEmbeddings < OpenAICompatibleEmbeddings
    def initialize(
      model : String = "text-embedding-3-small",
      api_key : String = ENV.fetch("OPENAI_API_KEY", ""),
      base_url : String = "https://api.openai.com/v1",
      dimensions : Int32? = nil,
      timeout : Time::Span = 60.seconds,
      max_retries : Int32 = 3,
      batch_size : Int32 = DEFAULT_BATCH_SIZE,
    )
      super(
        model: model,
        api_key: api_key,
        base_url: base_url,
        dimensions: dimensions,
        timeout: timeout,
        max_retries: max_retries,
        batch_size: batch_size
      )
    end
  end
end
