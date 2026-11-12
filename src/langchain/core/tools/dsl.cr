module LangChain::Core
  # `LambdaTool` permet d'instancier un outil ad hoc via un bloc prenant
  # les arguments JSON bruts sous forme de `String`.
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

  # `TypedLambdaTool` permet d'instancier un `TypedTool` ad hoc via un bloc prenant
  # directement le struct d'arguments typé et désérialisé.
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
