# Hiérarchie d'erreurs de `langchain.cr` (cf. implementation.md §4.2).
module LangChain::Errors
  class Error < Exception; end

  # Erreur renvoyée par un fournisseur LLM (statut HTTP non 2xx).
  class APIError < Error
    getter status_code : Int32

    def initialize(@status_code : Int32, message : String)
      super("API Error (#{@status_code}): #{message}")
    end
  end

  # 401/403 — clé d'API invalide ou absente.
  class AuthenticationError < APIError; end

  # 429 — quota dépassé ou limite de débit atteinte.
  class RateLimitError < APIError; end

  # Outil demandé introuvable dans le `ToolRegistry`.
  class ToolNotFoundError < Error; end

  # L'exécution d'un outil a échoué.
  class ToolExecutionError < Error; end

  # La sortie du modèle n'a pas pu être parsée.
  class OutputParserError < Error; end

  # L'agent a dépassé son nombre maximal d'itérations.
  class AgentMaxIterationsError < Error; end
end
