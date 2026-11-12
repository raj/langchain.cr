module LangChain::Core
  # Contrat d'un outil invocable par un modèle (tool calling).
  # Les arguments transitent en JSON brut : les désérialiser vers un struct
  # `JSON::Serializable` dans `call` (cf. implementation.md §2.6).
  abstract class Tool
    abstract def name : String
    abstract def description : String
    abstract def parameters_schema : JSON::Any
    abstract def call(args_json : String) : String

    # Outil strict : le fournisseur CONTRAINT les arguments au schéma
    # (constrained decoding — Anthropic `tools[].strict`, OpenAI
    # `function.strict`). `TypedTool` génère alors le schéma en mode
    # strict ; pour un schéma brut (`LambdaTool`), sa conformité au
    # sous-ensemble supporté relève de l'auteur.
    def strict? : Bool
      false
    end

    # Schéma au format OpenAI « Tools ». En mode strict, `parameters` doit
    # suivre les règles Structured Outputs (tout requis + unions null) —
    # c'est ce que produit `TypedTool#parameters_schema`.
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
