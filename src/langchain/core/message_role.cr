module LangChain::Core
  # Rôle d'un message dans une conversation.
  enum MessageRole
    System
    User
    Assistant
    Tool

    # Forme sérialisée minuscule (`"system"`, `"user"`, ...), utilisée par les
    # APIs de fournisseurs (OpenAI, Anthropic, Ollama) et par la fabrique
    # polymorphe `Message.parse`.
    def to_s : String
      super.downcase
    end

    # Relit un rôle depuis sa forme sérialisée.
    def self.from_s(value : String) : MessageRole
      parse(value.capitalize)
    end
  end
end
