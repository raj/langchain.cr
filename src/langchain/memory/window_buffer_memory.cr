module LangChain::Memory
  # Mémoire à fenêtre glissante : ne conserve que les `k` derniers messages.
  # Permet de borner la taille de la fenêtre de contexte et de maîtriser les coûts de tokens.
  class WindowBufferMemory < BaseChatHistory
    getter messages : Array(Core::Message) = Array(Core::Message).new
    getter k : Int32

    def initialize(@k : Int32 = 10)
      if @k < 1
        raise ArgumentError.new("k doit être au moins égal à 1 (reçu : #{@k})")
      end
    end

    def add_message(message : Core::Message) : Nil
      @messages << message
      while @messages.size > @k
        @messages.shift
      end
    end

    def clear : Nil
      @messages.clear
    end
  end
end
