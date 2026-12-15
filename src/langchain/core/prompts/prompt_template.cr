module LangChain::Core
  # Prompt template with `{variable_name}` variables.
  #
  # Literal braces: `{{` and `}}` (like LangChain.py f-strings)
  # — `"Answer in JSON: {{\"city\": \"{city}\"}}"` produces
  # `Answer in JSON: {"city": "Paris"}` and has only `city` as a variable.
  #
  # The LCEL contract exposes `PromptValue` as output (not `StringPromptValue`)
  # so that `template | model` compiles — Crystal generics being invariant
  # (cf. implementation.md §2.2/§2.3). The covariant `StringPromptValue` return
  # of `invoke` remains allowed.
  class PromptTemplate
    include Runnable(Hash(String, String), PromptValue)

    VAR_PATTERN = /\{([a-zA-Z0-9_]+)\}/
    # A single pass recognizes, from left to right: `{{`, `}}` (escapes)
    # or `{var}` — `{{var}}` is therefore the literal text `{var}`.
    TOKEN_PATTERN = /\{\{|\}\}|\{([a-zA-Z0-9_]+)\}/

    getter template : String
    getter input_variables : Set(String)

    def initialize(@template : String)
      @input_variables = extract_variables(@template)
    end

    def self.from_template(template : String) : self
      new(template)
    end

    # Substitution in a SINGLE PASS: a value containing `{other_var}` is
    # not re-substituted (anti-injection), and the block form neutralizes
    # the interpretation of `\1` sequences.
    def format(values : Hash(String, String)) : String
      validate_inputs!(values)
      @template.gsub(TOKEN_PATTERN) do |token|
        case token
        when "{{" then "{"
        when "}}" then "}"
        else           values.fetch($~[1], token)
        end
      end
    end

    def invoke(input : Hash(String, String), config : RunnableConfig? = nil) : StringPromptValue
      StringPromptValue.new(format(input))
    end

    private def extract_variables(text : String) : Set(String)
      vars = Set(String).new
      text.scan(TOKEN_PATTERN) do |match|
        if name = match[1]?
          vars << name
        end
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
