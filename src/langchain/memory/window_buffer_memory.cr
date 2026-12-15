module LangChain::Memory
  # Sliding-window memory: keeps only the last `k` messages.
  # Bounds the context window size and controls token costs.
  class WindowBufferMemory < BaseChatHistory
    getter messages : Array(Core::Message) = Array(Core::Message).new
    getter k : Int32

    def initialize(@k : Int32 = 10)
      if @k < 1
        raise ArgumentError.new("k must be at least 1 (got: #{@k})")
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
