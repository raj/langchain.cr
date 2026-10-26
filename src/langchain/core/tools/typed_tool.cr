module LangChain::Core
  # Outil typé : les arguments sont décrits par un struct incluant
  # `JSON::Serializable` **et** `WithJsonSchema`. La désérialisation est
  # automatique et typée, le schéma OpenAI généré à la compilation.
  #
  # ```
  # struct CalculatorArgs
  #   include JSON::Serializable
  #   include LangChain::Core::WithJsonSchema
  #
  #   getter a : Int32
  #   @[JSON::Field(description: "Second nombre")]
  #   getter b : Int32
  # end
  #
  # class CalculatorTool < LangChain::Core::TypedTool(CalculatorArgs)
  #   def name : String
  #     "calculator"
  #   end
  #
  #   def description : String
  #     "Additionne deux nombres."
  #   end
  #
  #   def execute(args : CalculatorArgs) : String
  #     (args.a + args.b).to_s
  #   end
  # end
  # ```
  abstract class TypedTool(ArgsT) < Tool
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

    # Schéma généré à la compilation à partir du struct d'arguments.
    def parameters_schema : JSON::Any
      ArgsT.json_schema
    end

    def call(args_json : String) : String
      execute(ArgsT.from_json(args_json))
    rescue ex : JSON::ParseException
      raise Errors::ToolExecutionError.new(
        "Arguments invalides pour l'outil '#{name}' : #{ex.message}")
    end
  end
end
