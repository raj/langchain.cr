module LangChain::Agents
  # Événement émis au fil de l'eau pendant l'exécution streamée d'un agent
  # (`ToolCallingAgent#run_stream`).
  #
  # Les deltas de texte ne distinguent pas « réflexion intermédiaire » et
  # « réponse finale » : on ne sait pas pendant l'émission si le tour sera
  # terminal — l'événement `Final` clôt le flux avec l'`AIMessage` complète.
  struct AgentStreamEvent
    enum Kind
      TextDelta         # fragment de texte du modèle (delta)
      ToolCallRequested # le modèle demande un outil (avant exécution)
      ToolResult        # résultat d'un outil exécuté
      Final             # réponse finale complète (AIMessage)
    end

    getter kind : Kind
    getter delta : String?                  # TextDelta
    getter tool_call : Core::ToolCall?      # ToolCallRequested / ToolResult
    getter tool_result : String?            # ToolResult
    getter? tool_error : Bool               # ToolResult : l'outil a échoué (erreur renvoyée au modèle)
    getter final_message : Core::AIMessage? # Final

    # Fragment de texte émis par le modèle.
    def self.text_delta(delta : String) : self
      new(Kind::TextDelta, delta: delta)
    end

    # Le modèle demande un outil (avant exécution).
    def self.tool_call_requested(tool_call : Core::ToolCall) : self
      new(Kind::ToolCallRequested, tool_call: tool_call)
    end

    # Un outil demandé a été exécuté : son résultat est disponible.
    # `error: true` — l'outil a échoué ; `result` est alors le message
    # d'erreur renvoyé au modèle (`ToolCallingAgent#handle_tool_errors?`).
    def self.tool_result(tool_call : Core::ToolCall, result : String, *, error : Bool = false) : self
      new(Kind::ToolResult, tool_call: tool_call, tool_result: result, tool_error: error)
    end

    # Réponse finale complète de l'agent.
    def self.final(message : Core::AIMessage) : self
      new(Kind::Final, final_message: message)
    end

    private def initialize(kind : Kind, delta : String? = nil,
                           tool_call : Core::ToolCall? = nil,
                           tool_result : String? = nil,
                           final_message : Core::AIMessage? = nil,
                           tool_error : Bool = false)
      @kind = kind
      @tool_error = tool_error
      @delta = delta
      @tool_call = tool_call
      @tool_result = tool_result
      @final_message = final_message
    end

    # Prédicats ergonomiques selon le type d'événement.
    def text_delta? : Bool
      @kind.text_delta?
    end

    def tool_call_requested? : Bool
      @kind.tool_call_requested?
    end

    def tool_result? : Bool
      @kind.tool_result?
    end

    def final? : Bool
      @kind.final?
    end
  end
end
