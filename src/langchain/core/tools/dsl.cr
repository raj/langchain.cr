module LangChain::Core
  # `LambdaTool` allows instantiating an ad hoc tool via a block taking
  # the raw JSON arguments as a `String`.
  class LambdaTool < Tool
    getter name : String
    getter description : String
    getter parameters_schema : JSON::Any
    getter? strict : Bool

    def initialize(
      @name : String,
      @description : String,
      @parameters_schema : JSON::Any = JSON::Any.new({
        "type"       => JSON::Any.new("object"),
        "properties" => JSON::Any.new(Hash(String, JSON::Any).new),
      }),
      @strict : Bool = false,
      &block : String -> String
    )
      @action = block
    end

    def call(args_json : String) : String
      @action.call(args_json)
    end
  end

  # `TypedLambdaTool` allows instantiating an ad hoc `TypedTool` via a block taking
  # the typed, deserialized arguments struct directly.
  class TypedLambdaTool(ArgsT) < TypedTool(ArgsT)
    getter name : String
    getter description : String

    def initialize(@name : String, @description : String, strict : Bool = false,
                   &block : ArgsT -> String)
      @action = block
      @strict = strict
    end

    def execute(args : ArgsT) : String
      @action.call(args)
    end
  end
end
