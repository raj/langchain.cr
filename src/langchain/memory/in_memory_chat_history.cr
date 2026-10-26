module LangChain::Memory
  # Historique de conversation complet stocké en mémoire vive.
  class InMemoryChatHistory < BaseChatHistory
    getter messages : Array(Core::Message) = Array(Core::Message).new

    def initialize(@messages : Array(Core::Message) = Array(Core::Message).new)
    end

    def add_message(message : Core::Message) : Nil
      @messages << message
    end

    def clear : Nil
      @messages.clear
    end
  end
end
