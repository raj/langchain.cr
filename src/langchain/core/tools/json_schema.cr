module LangChain::Core
  # Génération de JSON Schema à la compilation : un struct (ou class)
  # incluant `WithJsonSchema` expose `self.json_schema` construit à partir
  # de ses variables d'instance. Les descriptions se déclarent via
  # l'annotation standard `@[JSON::Field(description: "...")]`.
  #
  # Types mappés : `String` → string, `Bool` → boolean, `Int*` → integer,
  # `Float*` → number, `Array(T)` → array avec `items` (récursif), enum
  # (non `@[Flags]`) → string + `enum` (noms en snake_case, la forme de
  # `to_json` ; `from_json` les accepte), types incluant `WithJsonSchema` →
  # object (récursif), autres → schéma libre. Un ivar nilable ou doté d'une
  # valeur par défaut n'est pas listé dans `required`.
  #
  # Fidélité à `JSON::Serializable` : le nom de propriété est la clé JSON
  # (`@[JSON::Field(key: "userName")]`), et les champs `ignore: true` ou
  # `ignore_deserialize: true` (jamais lus par `from_json`) sont omis du
  # schéma.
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
  # - `Hash(...)` et les enums `@[Flags]` tombent dans le cas « schéma
  #   libre » (non supporté par le mode strict des APIs).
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
      # compile-time (clés, req, types) et `strict` est du code généré.
      def self.json_schema(strict : Bool = false) : ::JSON::Any
        {% verbatim do %}
          builder = ::LangChain::Core::SchemaBuilder.new(strict)
          {% for ivar in @type.instance_vars %}
            {%
              ann = ivar.annotation(::JSON::Field)
              skip = ann && (ann[:ignore] || ann[:ignore_deserialize])
            %}
            {% unless skip %}
              {%
                type = ivar.type
                if type.nilable?
                  non_nil = type.union_types.reject { |t| t.resolve == ::Nil }.first
                else
                  non_nil = type
                end
                key = (ann && ann[:key]) || ivar.name.stringify
                desc = ann && ann[:description]
                req = !type.nilable? && !ivar.has_default_value?
              %}
              builder.property({{ key }},
                ::LangChain::Core::SchemaBuilder.fragment({{ non_nil }}, strict),
                {{ desc }}, required: {{ req }})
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

    # Fragment de schéma d'un TYPE (résolu à la compilation, récursif pour
    # les tableaux et objets imbriqués). `strict` est l'expression runtime
    # propagée aux objets imbriqués.
    macro fragment(type, strict)
      {% t = type.resolve %}
      {% if t.union? %}
        {% t = t.union_types.reject { |m| m == ::Nil }.first %}
      {% end %}
      {% if t == ::String %}
        ::JSON::Any.new({"type" => ::JSON::Any.new("string")})
      {% elsif t == ::Bool %}
        ::JSON::Any.new({"type" => ::JSON::Any.new("boolean")})
      {% elsif t < ::Int %}
        ::JSON::Any.new({"type" => ::JSON::Any.new("integer")})
      {% elsif t < ::Float %}
        ::JSON::Any.new({"type" => ::JSON::Any.new("number")})
      {% elsif t < ::Array %}
        ::JSON::Any.new({
          "type"  => ::JSON::Any.new("array"),
          "items" => ::LangChain::Core::SchemaBuilder.fragment({{ t.type_vars.first }}, {{ strict }}),
        })
      {% elsif t < ::Enum && !t.annotation(::Flags) %}
        ::JSON::Any.new({
          "type" => ::JSON::Any.new("string"),
          "enum" => ::JSON::Any.new([
            {% for member in t.constants %}
              ::JSON::Any.new({{ member.stringify.underscore }}),
            {% end %}
          ] of ::JSON::Any),
        })
      {% elsif t < ::LangChain::Core::WithJsonSchema %}
        {{ t }}.json_schema({{ strict }})
      {% else %}
        ::JSON::Any.new({} of String => ::JSON::Any)
      {% end %}
    end

    # Déclare une propriété. En mode strict, un champ non requis (nilable
    # ou à défaut — les deux acceptent `null` explicite dans `from_json`)
    # reçoit une union `type: [T, "null"]` et devient requis.
    def property(name : String, fragment : JSON::Any, description : String?,
                 required : Bool) : Nil
      schema = fragment.as_h.dup
      schema["description"] = JSON::Any.new(description) if description
      if @strict && !required && (type = schema["type"]?)
        schema["type"] = JSON::Any.new([type, JSON::Any.new("null")])
        # `enum` est appliqué EN PLUS de `type` : sans `null` dans la liste,
        # la valeur nulle resterait interdite.
        if values = schema["enum"]?.try(&.as_a?)
          schema["enum"] = JSON::Any.new(values + [JSON::Any.new(nil)])
        end
      end
      @properties[name] = JSON::Any.new(schema)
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
  end
end
