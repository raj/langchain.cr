module LangChain::Core
  # Contrat d'un outil invocable par un modèle (tool calling).
  # Les arguments transitent en JSON brut : les désérialiser vers un struct
  # `JSON::Serializable` dans `call` (cf. implementation.md §2.6).
  abstract class Tool
    abstract def name : String
    abstract def description : String
    abstract def parameters_schema : JSON::Any
    abstract def call(args_json : String) : String

    # Schéma au format OpenAI « Tools ».
    def to_openai_schema : Hash(String, JSON::Any)
      {
        "type"     => JSON::Any.new("function"),
        "function" => JSON::Any.new({
          "name"        => JSON::Any.new(name),
          "description" => JSON::Any.new(description),
          "parameters"  => parameters_schema,
        }),
      }
    end
  end
end
