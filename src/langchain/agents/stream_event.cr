module LangChain::Agents
  # Event emitted incrementally during the streaming execution of an agent
  # (`ToolCallingAgent#run_stream`).
  #
  # Text deltas do not distinguish "intermediate reasoning" and
  # "final response": during emission it is not known whether the turn will be
  # terminal — the `Final` event closes the stream with the complete `AIMessage`.
  struct AgentStreamEvent
    enum Kind
      TextDelta         # text fragment from the model (delta)
      ToolCallRequested # the model requests a tool (before execution)
      ToolResult        # result of an executed tool
      Final             # complete final response (AIMessage)
    end

    getter kind : Kind
    getter delta : String?                  # TextDelta
    getter tool_call : Core::ToolCall?      # ToolCallRequested / ToolResult
    getter tool_result : String?            # ToolResult
    getter? tool_error : Bool               # ToolResult: the tool failed (error returned to the model)
    getter final_message : Core::AIMessage? # Final

    # Text fragment emitted by the model.
    def self.text_delta(delta : String) : self
      new(Kind::TextDelta, delta: delta)
    end

    # The model requests a tool (before execution).
    def self.tool_call_requested(tool_call : Core::ToolCall) : self
      new(Kind::ToolCallRequested, tool_call: tool_call)
    end

    # A requested tool has been executed: its result is available.
    # `error: true` — the tool failed; `result` is then the error message
    # returned to the model (`ToolCallingAgent#handle_tool_errors?`).
    def self.tool_result(tool_call : Core::ToolCall, result : String, *, error : Bool = false) : self
      new(Kind::ToolResult, tool_call: tool_call, tool_result: result, tool_error: error)
    end

    # Complete final response from the agent.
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

    # Ergonomic predicates based on the event type.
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
