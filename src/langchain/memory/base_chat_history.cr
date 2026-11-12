module LangChain::Memory
  # Contrat commun pour l'historique et la mémoire de conversation.
  # Les messages sont stockés sous forme de `Core::Message` polymorphes.
  abstract class BaseChatHistory
    abstract def messages : Array(Core::Message)
    abstract def add_message(message : Core::Message) : Nil
    abstract def clear : Nil

    def add_messages(msgs : Array(Core::Message)) : Nil
      msgs.each { |m| add_message(m) }
    end

    def add_user_message(content : String) : Nil
      add_message(Core::HumanMessage.new(content))
    end

    def add_ai_message(content : String) : Nil
      add_message(Core::AIMessage.new(content))
    end

    def add_system_message(content : String) : Nil
      add_message(Core::SystemMessage.new(content))
    end

    # Sérialisation JSON pour persistance (fichiers, bases de données, cache).
    def to_json : String
      messages.to_json
    end

    # Charge une conversation sérialisée (via `to_json`) DANS cette instance :
    # le contenu courant est remplacé. Retourne `self` pour chaîner.
    #
    # ```
    # history = InMemoryChatHistory.new.from_json(json)
    # memory = WindowBufferMemory.new(k: 5).from_json(json) # fenêtre respectée
    # ```
    #
    # `WindowBufferMemory` ne conserve ainsi que ses k derniers messages au
    # chargement — la sémantique de la fenêtre glissante est préservée.
    def from_json(json : String) : self
      parsed = Array(Core::Message).from_json(json)
      clear
      parsed.each { |message| add_message(message) }
      self
    end
  end
end
