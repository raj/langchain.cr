module LangChain::Providers
  # Official OpenAI embeddings model (default endpoint `https://api.openai.com/v1`).
  # Recommended default model: `text-embedding-3-small`.
  #
  # ```
  # embeddings = OpenAIEmbeddings.new("text-embedding-3-small")
  # vectors = embeddings.embed_documents(["Hello", "World"])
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
