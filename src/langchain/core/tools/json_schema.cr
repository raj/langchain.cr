module LangChain::Core
  # Génération de JSON Schema à la compilation : un struct (ou class)
  # incluant `WithJsonSchema` expose `self.json_schema` construit à partir
  # de ses variables d'instance. Les descriptions se déclarent via
  # l'annotation standard `@[JSON::Field(description: "...")]`.
  #
  # Types mappés : `String` → string, `Bool` → boolean, `Int*` → integer,
  # `Float*` → number, `Array` → array, types imbriquant `WithJsonSchema`
  # → object (récursif), autres → schéma libre. Un ivar nilable ou doté
  # d'une valeur par défaut n'est pas listé dans `required`.
  #
  # ## Mode strict (`json_schema(strict: true)`)
  # Format exigé par les sorties structurées (OpenAI Structured Outputs,
  # Anthropic `output_config`) — vérifié empiriquement sur Crystal 1.18 :
  # `null` explicite est accepté par `JSON::Serializable` pour un champ
  # **nilable** (→ `nil`) et pour un champ **à valeur par défaut** (défaut
  # conservé), mais refusé pour un champ pur. En mode strict :
  # - TOUS les champs sont requis (contrainte des APIs) ;
  # - nilables et champs à défaut émettent une union `type: [T, "null"]`
  #   (optionnalité exprimée par null) ;
  # - les champs purs restent `type: T` (null ferait échouer `from_json`) ;
  # - la racine reçoit `additionalProperties: false`.
  #
  # ## Limites connues
  # - Les unions (`Int32 | String`) sont mappées sur le PREMIER type non
  #   nil de l'union — le schéma généré est alors approximatif.
  # - `Array(T)` produit `{"type": "array"}` sans `items` (le type des
  #   éléments n'est pas décrit).
  # - Les enums et `Hash(...)` tombent dans le cas « schéma libre ».
  #
  # ```
  # struct CalculatorArgs
  #   include JSON::Serializable
  #   include LangChain::Core::WithJsonSchema
  #
  #   getter a : Int32
  #   @[JSON::Field(description: "Second nombre")]
  #   getter b : Int32?
  # end
  #
  # CalculatorArgs.json_schema # => {"type" => "object", "properties" => {...}, ...}
  # ```
  module WithJsonSchema
    macro included
      # `strict : Bool = false` : mode strict des sorties structurées
      # (cf. doc du module). Paramètre RUNTIME — la décision vit dans le
      # `SchemaBuilder` ; les interpolations macro restent des littéraux
      # compile-time (req, types) et `strict` est du code généré.
      def self.json_schema(strict : Bool = false) : ::JSON::Any
        {% verbatim do %}
          builder = ::LangChain::Core::SchemaBuilder.new(strict)
          {% for ivar in @type.instance_vars %}
            {%
              type = ivar.type
              if type.nilable?
                non_nil = type.union_types.reject { |t| t.resolve == ::Nil }.first
              else
                non_nil = type
              end
              ann = ivar.annotation(::JSON::Field)
              desc = ann && ann[:description]
              req = !type.nilable? && !ivar.has_default_value?
            %}
            {% if non_nil.resolve == ::String %}
              builder.string({{ ivar.name.stringify }}, {{ desc }}, required: {{ req }})
            {% elsif non_nil.resolve == ::Bool %}
              builder.boolean({{ ivar.name.stringify }}, {{ desc }}, required: {{ req }})
            {% elsif non_nil.resolve < ::Int %}
              builder.integer({{ ivar.name.stringify }}, {{ desc }}, required: {{ req }})
            {% elsif non_nil.resolve < ::Float %}
              builder.number({{ ivar.name.stringify }}, {{ desc }}, required: {{ req }})
            {% elsif non_nil.resolve < ::Array %}
              builder.array({{ ivar.name.stringify }}, {{ desc }}, required: {{ req }})
            {% elsif non_nil.resolve < ::LangChain::Core::WithJsonSchema %}
              builder.object_schema({{ ivar.name.stringify }}, {{ non_nil }}.json_schema(strict), required: {{ req }})
            {% else %}
              builder.any({{ ivar.name.stringify }}, {{ desc }}, required: {{ req }})
            {% end %}
          {% end %}
          builder.to_schema
        {% end %}
      end
    end
  end

  # Constructeur runtime piloté par la macro `WithJsonSchema` (usage interne).
  #
  # Mode strict (`new(strict: true)`) : TOUS les champs deviennent requis ;
  # un champ passé avec `required: false` (nilable ou à valeur par défaut —
  # les deux acceptent `null` explicite dans `from_json`) émet une union
  # `type: [T, "null"]` ; la racine reçoit `additionalProperties: false`.
  class SchemaBuilder
    @properties = Hash(String, JSON::Any).new
    @required = [] of JSON::Any

    def initialize(@strict : Bool = false)
    end

    def string(name : String, description : String?, required : Bool) : Nil
      add(name, {"type" => JSON::Any.new("string")}, description, required)
    end

    def boolean(name : String, description : String?, required : Bool) : Nil
      add(name, {"type" => JSON::Any.new("boolean")}, description, required)
    end

    def integer(name : String, description : String?, required : Bool) : Nil
      add(name, {"type" => JSON::Any.new("integer")}, description, required)
    end

    def number(name : String, description : String?, required : Bool) : Nil
      add(name, {"type" => JSON::Any.new("number")}, description, required)
    end

    def array(name : String, description : String?, required : Bool) : Nil
      add(name, {"type" => JSON::Any.new("array")}, description, required)
    end

    def any(name : String, description : String?, required : Bool) : Nil
      # Schéma libre : pas de champ `type` à unionner en mode strict.
      add(name, Hash(String, JSON::Any).new, description, required)
    end

    def object_schema(name : String, schema : JSON::Any, required : Bool) : Nil
      if @strict
        if hash = schema.as_h?
          hash = hash.dup
          unless required
            hash["type"] = nullable_type(JSON::Any.new("object"))
          end
          schema = JSON::Any.new(hash)
        end
      end
      @properties[name] = schema
      @required << JSON::Any.new(name) if required || @strict
    end

    def to_schema : JSON::Any
      root = {
        "type"       => JSON::Any.new("object"),
        "properties" => JSON::Any.new(@properties),
        "required"   => JSON::Any.new(@required),
      }
      root["additionalProperties"] = JSON::Any.new(false) if @strict
      JSON::Any.new(root)
    end

    private def add(name : String, type_fragment : Hash(String, JSON::Any),
                    description : String?, required : Bool) : Nil
      if description
        type_fragment["description"] = JSON::Any.new(description)
      end
      if @strict && !required
        # Optionnalité en mode strict : union du type avec null
        # (`from_json` accepte null pour nilable ET pour défaut conservé).
        type_fragment["type"] = nullable_type(type_fragment["type"]) if type_fragment["type"]?
      end
      @properties[name] = JSON::Any.new(type_fragment)
      @required << JSON::Any.new(name) if required || @strict
    end

    private def nullable_type(type : JSON::Any) : JSON::Any
      JSON::Any.new([type, JSON::Any.new("null")])
    end
  end
end
