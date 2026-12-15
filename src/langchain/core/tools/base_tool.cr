module LangChain::Core
  # Contract of a tool invocable by a model (tool calling).
  # Arguments travel as raw JSON: deserialize them into a struct
  # `JSON::Serializable` in `call` (cf. implementation.md §2.6).
  abstract class Tool
    abstract def name : String
    abstract def description : String
    abstract def parameters_schema : JSON::Any
    abstract def call(args_json : String) : String

    # Strict tool: the provider CONSTRAINS the arguments to the schema
    # (constrained decoding — Anthropic `tools[].strict`, OpenAI
    # `function.strict`). `TypedTool` then generates the schema in
    # strict mode; for a raw schema (`LambdaTool`), its compliance with the
    # supported subset is up to the author.
    def strict? : Bool
      false
    end

    # Schema in OpenAI "Tools" format. In strict mode, `parameters` must
    # follow the Structured Outputs rules (all required + null unions) —
    # this is what `TypedTool#parameters_schema` produces.
    def to_openai_schema : Hash(String, JSON::Any)
      function = {
        "name"        => JSON::Any.new(name),
        "description" => JSON::Any.new(description),
        "parameters"  => parameters_schema,
      } of String => JSON::Any
      function["strict"] = JSON::Any.new(true) if strict?
      {
        "type"     => JSON::Any.new("function"),
        "function" => JSON::Any.new(function),
      }
    end
  end
end
