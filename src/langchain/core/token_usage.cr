module LangChain::Core
  # Compteur de consommation de tokens rapporté par le fournisseur.
  struct TokenUsage
    include JSON::Serializable

    getter prompt_tokens : Int32
    getter completion_tokens : Int32
    getter total_tokens : Int32

    def initialize(@prompt_tokens : Int32 = 0, @completion_tokens : Int32 = 0, @total_tokens : Int32 = 0)
    end

    def +(other : TokenUsage) : TokenUsage
      TokenUsage.new(
        prompt_tokens: @prompt_tokens + other.prompt_tokens,
        completion_tokens: @completion_tokens + other.completion_tokens,
        total_tokens: @total_tokens + other.total_tokens
      )
    end
  end
end
