module LangChain::Core
  # Template de prompt avec variables `{nom_variable}`.
  #
  # Le contrat LCEL expose `PromptValue` en sortie (et non `StringPromptValue`)
  # pour que `template | model` compile — les générics Crystal étant invariants
  # (cf. implementation.md §2.2/§2.3). Le retour covariant `StringPromptValue`
  # de `invoke` reste autorisé.
  class PromptTemplate
    include Runnable(Hash(String, String), PromptValue)

    VAR_PATTERN = /\{([a-zA-Z0-9_]+)\}/

    getter template : String
    getter input_variables : Set(String)

    def initialize(@template : String)
      @input_variables = extract_variables(@template)
    end

    def self.from_template(template : String) : self
      new(template)
    end

    # Substitution en PASSE UNIQUE : une valeur contenant `{autre_var}` n'est
    # pas re-substituée (anti-injection), et la forme bloc neutralise
    # l'interprétation des séquences `\1`.
    def format(values : Hash(String, String)) : String
      validate_inputs!(values)
      @template.gsub(VAR_PATTERN) do
        values.fetch($~[1], $~[0])
      end
    end

    def invoke(input : Hash(String, String), config : RunnableConfig? = nil) : StringPromptValue
      StringPromptValue.new(format(input))
    end

    private def extract_variables(text : String) : Set(String)
      vars = Set(String).new
      text.scan(VAR_PATTERN) do |match|
        vars << match[1]
      end
      vars
    end

    private def validate_inputs!(values : Hash(String, String))
      missing = @input_variables - values.keys.to_set
      unless missing.empty?
        raise ArgumentError.new("Missing prompt variables: #{missing.join(", ")}")
      end
    end
  end
end
