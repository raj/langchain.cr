module LangChain::Core
  # Valeur produite par un template de prompt et consommée par un modèle de
  # langage. Type pivot du contrat LCEL : les templates exposent
  # `Runnable(_, PromptValue)` et les modèles `Runnable(PromptValue, AIMessage)`
  # (cf. implementation.md §2.2/§2.4 — les générics Crystal étant invariants,
  # ce contrat abstrait est ce qui permet à `prompt | model` de compiler).
  abstract struct PromptValue
    abstract def to_string : String
    abstract def to_messages : Array(Message)
  end

  # Prompt textuel simple (issu d'un `PromptTemplate`).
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

  # Prompt conversationnel (issu d'un `ChatPromptTemplate`).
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
