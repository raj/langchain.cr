module LangChain::Core
  # Compile-time JSON Schema generation: a struct (or class)
  # including `WithJsonSchema` exposes `self.json_schema` built from
  # its instance variables. Descriptions are declared via
  # the standard `@[JSON::Field(description: "...")]` annotation.
  #
  # Mapped types: `String` → string, `Bool` → boolean, `Int*` → integer,
  # `Float*` → number, `Array(T)` → array with `items` (recursive), enum
  # (not `@[Flags]`) → string + `enum` (snake_case names, the form
  # of `to_json`; `from_json` accepts them), types including `WithJsonSchema` →
  # object (recursive), others → free schema. A nilable ivar or one with a
  # default value is not listed in `required`.
  #
  # Fidelity to `JSON::Serializable`: the property name is the JSON key
  # (`@[JSON::Field(key: "userName")]`), and fields with `ignore: true` or
  # `ignore_deserialize: true` (never read by `from_json`) are omitted from the
  # schema.
  #
  # ## Strict mode (`json_schema(strict: true)`)
  # Format required by structured outputs (OpenAI Structured Outputs,
  # Anthropic `output_config`) — empirically verified on Crystal 1.18:
  # explicit `null` is accepted by `JSON::Serializable` for a **nilable** field
  # (→ `nil`) and for a field **with a default value** (default
  # kept), but refused for a pure field. In strict mode:
  # - ALL fields are required (API constraint);
  # - nilables and fields with a default emit a `type: [T, "null"]` union
  #   (optionality expressed by null);
  # - pure fields remain `type: T` (null would make `from_json` fail);
  # - the root receives `additionalProperties: false`.
  #
  # ## Known limits
  # - Unions (`Int32 | String`) are mapped onto the FIRST non-nil type
  #   of the union — the generated schema is then approximate.
  # - `Hash(...)` and `@[Flags]` enums fall into the "free schema" case
  #   (not supported by the APIs' strict mode).
  #
  # ```
  # struct CalculatorArgs
  #   include JSON::Serializable
  #   include LangChain::Core::WithJsonSchema
  #
  #   getter a : Int32
  #   @[JSON::Field(description: "Second number")]
  #   getter b : Int32?
  # end
  #
  # CalculatorArgs.json_schema # => {"type" => "object", "properties" => {...}, ...}
  # ```
  module WithJsonSchema
    macro included
      # `strict : Bool = false`: strict mode of structured outputs
      # (cf. module doc). RUNTIME parameter — the decision lives in the
      # `SchemaBuilder`; macro interpolations remain compile-time literals
      # (keys, req, types) and `strict` is generated code.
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

  # Runtime builder driven by the `WithJsonSchema` macro (internal use).
  #
  # Strict mode (`new(strict: true)`): ALL fields become required;
  # a field passed with `required: false` (nilable or with a default value —
  # both accept explicit `null` in `from_json`) emits a union
  # `type: [T, "null"]`; the root receives `additionalProperties: false`.
  class SchemaBuilder
    @properties = Hash(String, JSON::Any).new
    @required = [] of JSON::Any

    def initialize(@strict : Bool = false)
    end

    # Schema fragment of a TYPE (resolved at compile time, recursive for
    # arrays and nested objects). `strict` is the runtime expression
    # propagated to nested objects.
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

    # Declares a property. In strict mode, a non-required field (nilable
    # or with a default — both accept explicit `null` in `from_json`)
    # receives a `type: [T, "null"]` union and becomes required.
    def property(name : String, fragment : JSON::Any, description : String?,
                 required : Bool) : Nil
      schema = fragment.as_h.dup
      schema["description"] = JSON::Any.new(description) if description
      if @strict && !required && (type = schema["type"]?)
        schema["type"] = JSON::Any.new([type, JSON::Any.new("null")])
        # `enum` is applied IN ADDITION to `type`: without `null` in the list,
        # the null value would remain forbidden.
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
