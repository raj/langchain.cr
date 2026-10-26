module LangChain::Core
  # Appel d'outil demandé par le modèle (format OpenAI « function calling »).
  # `arguments` est une chaîne JSON brute, à désérialiser vers un struct
  # `JSON::Serializable` côté outil.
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

    # Constructeur ergonomique : `ToolCall.new(id: "call_1", name: "weather", arguments: %({}))`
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

  # Fragment d'appel d'outil reçu en streaming : `id` et `name` n'arrivent
  # que sur le premier fragment, `arguments_delta` se concatène fragment
  # après fragment (fusion par index côté provider, cf. §2.5 du plan).
  struct ToolCallChunk
    getter index : Int32
    getter id : String?
    getter name : String?
    getter arguments_delta : String?

    def initialize(@index : Int32, @id : String? = nil, @name : String? = nil, @arguments_delta : String? = nil)
    end
  end
end
