module LangChain::Core
  # Typed tool: arguments are described by a struct including
  # `JSON::Serializable` **and** `WithJsonSchema`. Deserialization is
  # automatic and typed, the OpenAI schema generated at compile time.
  #
  # ```
  # struct CalculatorArgs
  #   include JSON::Serializable
  #   include LangChain::Core::WithJsonSchema
  #
  #   getter a : Int32
  #   @[JSON::Field(description: "Second number")]
  #   getter b : Int32
  # end
  #
  # class CalculatorTool < LangChain::Core::TypedTool(CalculatorArgs)
  #   def name : String
  #     "calculator"
  #   end
  #
  #   def description : String
  #     "Adds two numbers."
  #   end
  #
  #   def execute(args : CalculatorArgs) : String
  #     (args.a + args.b).to_s
  #   end
  # end
  # ```
  abstract class TypedTool(ArgsT) < Tool
    # IMPORTANT — do not remove this block.
    # Without it, `Tool#to_openai_schema` (defined in the non-generic
    # superclass) does NOT find the concrete methods of the generic class
    # `TypedTool(ArgsT)`: the compiler then reports
    # "no overload matches ... #parameters_schema". This block materializes
    # the methods in each concrete subclass (Crystal generic dispatch —
    # empirically observed, cf. spec/core/tools_spec.cr).
    macro inherited
      def parameters_schema : JSON::Any
        super
      end

      def call(args_json : String) : String
        super(args_json)
      end
    end

    abstract def name : String
    abstract def description : String
    abstract def execute(args : ArgsT) : String

    # Strict mode (cf. `Tool#strict?`): `parameters_schema` then generates
    # the STRICT schema (all fields required, nilables and defaults in a
    # `type: [T, "null"]` union, `additionalProperties: false`).
    property strict : Bool = false

    def strict? : Bool
      @strict
    end

    # Schema generated at compile time from the arguments struct
    # (optional strict mode, cf. `Tool#strict?`).
    def parameters_schema : JSON::Any
      ArgsT.json_schema(strict: @strict)
    end

    # Only DESERIALIZATION is reframed as "invalid arguments":
    # a JSON error raised by `execute` itself (e.g. parsing of an
    # API response inside the tool) is not blamed on the model — it is
    # normalized by `ToolRegistry#execute` like any tool failure.
    def call(args_json : String) : String
      args = begin
        ArgsT.from_json(args_json)
      rescue ex : JSON::ParseException
        # NB: JSON::SerializableError (missing/mistyped field) inherits from
        # JSON::ParseException — both cases are covered.
        raise Errors::ToolExecutionError.new(
          "Invalid arguments for tool '#{name}': #{ex.message}")
      end
      execute(args)
    end
  end
end
