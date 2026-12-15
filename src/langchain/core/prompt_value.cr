module LangChain::Core
  # Value produced by a prompt template and consumed by a language
  # model. Pivot type of the LCEL contract: templates expose
  # `Runnable(_, PromptValue)` and models expose `Runnable(PromptValue, AIMessage)`
  # (cf. implementation.md §2.2/§2.4 — Crystal generics being invariant,
  # this abstract contract is what allows `prompt | model` to compile).
  abstract struct PromptValue
    abstract def to_string : String
    abstract def to_messages : Array(Message)
  end

  # Simple textual prompt (from a `PromptTemplate`).
  struct StringPromptValue < PromptValue
    getter text : String

    def initialize(@text : String)
    end

    def to_string : String
      @text
    end

    def to_messages : Array(Message)
      [HumanMessage.new(@text).as(Message)]
    end
  end

  # Conversational prompt (from a `ChatPromptTemplate`).
  struct ChatPromptValue < PromptValue
    getter messages : Array(Message)

    def initialize(@messages : Array(Message))
    end

    def to_string : String
      @messages.map { |m| "#{m.role}: #{m.content}" }.join("\n")
    end

    def to_messages : Array(Message)
      @messages
    end
  end
end
