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

  # Échec de persistance — fichier d'historique illisible (corrompu) ou
  # non inscriptible (cf. Memory::FileChatHistory).
  class PersistenceError < Error; end

  # Réponse du fournisseur illisible : statut 2xx mais corps inattendu
  # (p.ex. un proxy qui intercepte la requête et renvoie du HTML).
  class MalformedResponseError < Error
    getter body : String

    def initialize(reason : String, @body : String)
      super("#{reason} — corps : #{snippet(@body)}")
    end

    # Tronquature sûre UTF-8 (une découpe au octet pourrait casser un caractère).
    private def snippet(body : String) : String
      body = body.each_char.first(200).join
      body.size == 200 ? "#{body}…" : body
    end
  end

  # Délai max de lecture/écriture socket dépassé (`RunnableConfig#timeout`).
  class TimeoutError < Error; end

  # Échec protocolaire MCP (handshake, transport JSON-RPC malformé, ...).
  class MCPError < Error; end

  # Le serveur MCP n'a pas répondu dans le délai imparti.
  class MCPTimeoutError < MCPError; end
end
