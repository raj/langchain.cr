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
      def self.json_schema : ::JSON::Any
        {% verbatim do %}
          builder = ::LangChain::Core::SchemaBuilder.new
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
              builder.object_schema({{ ivar.name.stringify }}, {{ non_nil }}.json_schema, required: {{ req }})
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
  class SchemaBuilder
    @properties = Hash(String, JSON::Any).new
    @required = [] of JSON::Any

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
      add(name, Hash(String, JSON::Any).new, description, required)
    end

    def object_schema(name : String, schema : JSON::Any, required : Bool) : Nil
      @properties[name] = schema
      @required << JSON::Any.new(name) if required
    end

    def to_schema : JSON::Any
      JSON::Any.new({
        "type"       => JSON::Any.new("object"),
        "properties" => JSON::Any.new(@properties),
        "required"   => JSON::Any.new(@required),
      })
    end

    private def add(name : String, type_fragment : Hash(String, JSON::Any),
                    description : String?, required : Bool) : Nil
      if description
        type_fragment["description"] = JSON::Any.new(description)
      end
      @properties[name] = JSON::Any.new(type_fragment)
      @required << JSON::Any.new(name) if required
    end
  end
end
