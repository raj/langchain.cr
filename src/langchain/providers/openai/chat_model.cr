module LangChain::Providers
  # Modèle OpenAI officiel (endpoint par défaut `api.openai.com`).
  # Voir `OpenAICompatibleChatModel` pour les options.
  #
  # Différence : le plafond de génération est envoyé en
  # `max_completion_tokens` (`max_tokens` est déprécié par OpenAI et refusé
  # par les modèles de raisonnement o-series / gpt-5).
  class OpenAIChatModel < OpenAICompatibleChatModel
    protected def max_tokens_key : String
      "max_completion_tokens"
    end
  end
end
