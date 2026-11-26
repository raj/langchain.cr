module LangChain::Providers
  # Modèle Ollama local, via l'endpoint compatible OpenAI (`/v1`, disponible
  # sur tous les serveurs Ollama récents). Aucune clé requise.
  #
  # ```
  # model = OllamaChatModel.new("llama3.1")
  # ```
  class OllamaChatModel < OpenAICompatibleChatModel
    def initialize(
      model : String,
      base_url : String = "http://localhost:11434/v1",
      api_key : String = "ollama",
      temperature : Float64? = nil,
      max_tokens : Int32? = nil,
      top_p : Float64? = nil,
      stop : Array(String)? = nil,
      timeout : Time::Span = 120.seconds,
      max_retries : Int32 = 3,
    )
      super(
        model,
        api_key: api_key,
        base_url: base_url,
        temperature: temperature,
        max_tokens: max_tokens,
        top_p: top_p,
        stop: stop,
        timeout: timeout,
        max_retries: max_retries
      )
    end
  end
end
