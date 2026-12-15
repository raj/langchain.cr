module LangChain::Core
  # Role of a message in a conversation.
  enum MessageRole
    System
    User
    Assistant
    Tool

    # Lowercase serialized form (`"system"`, `"user"`, ...), used by the
    # provider APIs (OpenAI, Anthropic, Ollama) and by the polymorphic
    # `Message.parse` factory.
    def to_s : String
      super.downcase
    end

    # Reads a role back from its serialized form.
    def self.from_s(value : String) : MessageRole
      parse(value.capitalize)
    end
  end
end
