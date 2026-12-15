module LangChain::Memory
  # Common contract for conversation history and memory.
  # Messages are stored as polymorphic `Core::Message`s.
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

    # JSON serialization for persistence (files, databases, cache).
    def to_json : String
      messages.to_json
    end

    # Loads a serialized conversation (via `to_json`) INTO this instance:
    # the current content is replaced. Returns `self` for chaining.
    #
    # ```
    # history = InMemoryChatHistory.new.from_json(json)
    # memory = WindowBufferMemory.new(k: 5).from_json(json) # window respected
    # ```
    #
    # `WindowBufferMemory` thus keeps only its last k messages on
    # loading — the sliding window semantics are preserved.
    def from_json(json : String) : self
      parsed = Array(Core::Message).from_json(json)
      clear
      parsed.each { |message| add_message(message) }
      self
    end
  end
end
