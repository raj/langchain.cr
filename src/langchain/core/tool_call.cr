module LangChain::Core
  # Tool call requested by the model (OpenAI "function calling" format).
  # `arguments` is a raw JSON string, to be deserialized into a
  # `JSON::Serializable` struct on the tool side.
  struct ToolCall
    include JSON::Serializable

    getter id : String
    getter type : String = "function"
    getter function : FunctionCall

    struct FunctionCall
      include JSON::Serializable
      getter name : String
      getter arguments : String

      def initialize(@name : String, @arguments : String)
      end
    end

    def initialize(@id : String, @function : FunctionCall, @type : String = "function")
    end

    # Convenience constructor: `ToolCall.new(id: "call_1", name: "weather", arguments: %({}))`
    def initialize(id : String, name : String, arguments : String)
      @id = id
      @function = FunctionCall.new(name, arguments)
    end

    def name : String
      @function.name
    end

    def arguments : String
      @function.arguments
    end
  end

  # Fragment of a tool call received while streaming: `id` and `name` only arrive
  # on the first fragment, `arguments_delta` is concatenated fragment
  # after fragment (merged by index on the provider side, cf. §2.5 of the plan).
  struct ToolCallChunk
    getter index : Int32
    getter id : String?
    getter name : String?
    getter arguments_delta : String?

    def initialize(@index : Int32, @id : String? = nil, @name : String? = nil, @arguments_delta : String? = nil)
    end
  end
end
