module LangChain::Providers
  # Official OpenAI model (default endpoint `api.openai.com`).
  # See `OpenAICompatibleChatModel` for the options.
  #
  # Difference: the generation cap is sent as
  # `max_completion_tokens` (`max_tokens` is deprecated by OpenAI and refused
  # by o-series / gpt-5 reasoning models).
  class OpenAIChatModel < OpenAICompatibleChatModel
    protected def max_tokens_key : String
      "max_completion_tokens"
    end
  end
end
