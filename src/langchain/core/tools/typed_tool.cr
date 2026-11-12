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
    # IMPORTANT — ne pas supprimer ce bloc.
    # Sans lui, `Tool#to_openai_schema` (définie dans la superclasse
    # non générique) ne trouve PAS les méthodes concrètes de la classe
    # générique `TypedTool(ArgsT)` : le compilateur signe alors
    # « no overload matches ... #parameters_schema ». Ce bloc matérialise
    # les méthodes dans chaque sous-classe concrète (dispatch générique
    # Crystal — constaté empiriquement, cf. spec/core/tools_spec.cr).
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

    # Mode strict (cf. `Tool#strict?`) : `parameters_schema` génère alors
    # le schéma STRICT (tous les champs requis, nilables et défauts en
    # union `type: [T, "null"]`, `additionalProperties: false`).
    property strict : Bool = false

    def strict? : Bool
      @strict
    end

    # Schéma généré à la compilation à partir du struct d'arguments
    # (mode strict optionnel, cf. `Tool#strict?`).
    def parameters_schema : JSON::Any
      ArgsT.json_schema(strict: @strict)
    end

    def call(args_json : String) : String
      execute(ArgsT.from_json(args_json))
    rescue ex : JSON::ParseException | JSON::SerializableError
      # Revue : les champs manquants/mal typés lèvent JSON::SerializableError
      # (pas seulement ParseException) — les deux doivent être normalisées.
      raise Errors::ToolExecutionError.new(
        "Arguments invalides pour l'outil '#{name}' : #{ex.message}")
    end
  end
end
