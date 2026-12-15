module LangChain::Core
  # Output format constraint requested from the API (`with_response_format`).
  #
  # | Variant      | OpenAI (`response_format`)          | Anthropic (`output_config.format`) |
  # |--------------|-------------------------------------|------------------------------------|
  # | `Text`       | nothing (default)                   | nothing (default)                  |
  # | `JsonObject` | `{"type":"json_object"}` (JSON mode)| **not supported** → ArgumentError  |
  # | `JsonSchema` | `json_schema` (Structured Outputs)  | `{"type":"json_schema","schema"}`  |
  #
  # ```
  # model.with_response_format(ResponseFormat.json_object)
  # model.with_response_format(ResponseFormat.json_schema(schema))
  # model.with_response_format(ResponseFormat.for(MyArgs)) # WithJsonSchema
  # ```
  #
  # NB (OpenAI JSON mode): the API requires the word "JSON" to appear in
  # the messages — it is up to the caller to ensure this (the system message of
  # `StructuredOutputRunnable` already contains it).
  #
  # NB (strict schemas): both APIs in schema mode require
  # `additionalProperties: false` and ALL fields in `required`. For
  # a schema derived from `ResponseFormat.for(T)`, the generator produces this
  # format directly (strict mode) AND faithfully expresses optionality:
  # nilables and fields with a default value emit `type: [T, "null"]`
  # (`from_json` accepts `null` in both cases), pure fields remain
  # at a concrete type. For a RAW schema (passed to `json_schema`),
  # `JsonSchemaStrictifier` does what it can a posteriori: all fields
  # required, but optionality via a null union is then up to you.
  struct ResponseFormat
    enum Kind
      Text       # no constraint (API default)
      JsonObject # any valid JSON (OpenAI JSON mode)
      JsonSchema # precise schema (OpenAI Structured Outputs / output_config)
    end

    getter kind : Kind
    getter schema : JSON::Any? # required if `Kind::JsonSchema`
    getter schema_name : String
    getter strict : Bool

    def initialize(@kind : Kind, @schema : JSON::Any? = nil,
                   @schema_name : String = "response", @strict : Bool = true)
      if @kind.json_schema? && @schema.nil?
        raise ArgumentError.new(
          "ResponseFormat::JsonSchema requires a schema (ResponseFormat.json_schema(schema) or .for(T))"
        )
      end
    end

    def self.text : self
      new(Kind::Text)
    end

    def self.json_object : self
      new(Kind::JsonObject)
    end

    def self.json_schema(schema : JSON::Any, *, name : String = "response",
                         strict : Bool = true) : self
      new(Kind::JsonSchema, schema, name, strict)
    end

    # Factory backed by a type including `WithJsonSchema` (verified at
    # compile time): the schema is the one the type already generates for
    # tools. The default name is the type in snake_case.
    #
    # In `strict` mode (default), the schema is generated in STRICT MODE
    # (`json_schema(strict: true)`): all fields required, nilables and
    # fields with a default in a `type: [T, "null"]` union (optionality faithful to the
    # capabilities of `from_json`), `additionalProperties: false` — the
    # re-strictification by `JsonSchemaStrictifier` is idempotent.
    def self.for(type : T.class, *, name : String? = nil,
                 strict : Bool = true) : self forall T
      {% unless T < ::LangChain::Core::WithJsonSchema %}
        {{ raise "#{T} must include LangChain::Core::WithJsonSchema for ResponseFormat.for(#{T}) — missing self.json_schema" }}
      {% end %}
      json_schema({{ T }}.json_schema(strict: strict),
        name: name || sanitize_schema_name({{ T.stringify.underscore }}), strict: strict)
    end

    # Schema name conforming to the APIs (OpenAI: `^[a-zA-Z0-9_-]{1,64}$`):
    # `my_app::weather(int32)` → `my_app_weather_int32`.
    def self.sanitize_schema_name(type_name : String) : String
      cleaned = type_name.gsub(/[^a-zA-Z0-9_-]+/, "_").strip('_')
      cleaned = "response" if cleaned.empty?
      cleaned[0, 64]
    end

    def text? : Bool
      @kind.text?
    end

    def json_object? : Bool
      @kind.json_object?
    end

    def json_schema? : Bool
      @kind.json_schema?
    end
  end

  # Puts a JSON Schema into the format required by structured outputs
  # (OpenAI `strict: true` and Anthropic `output_config.format`):
  #
  # - each `{"type": "object"}` node declaring `properties` receives
  #   `additionalProperties: false`;
  # - `required` is completed with ALL the keys of `properties`.
  #
  # Traversal is recursive: `properties`, `items`, reusable
  # definitions (`$defs`, `definitions` — targets of `$ref`) and
  # combinators (`anyOf`, `oneOf`, `allOf`); a node whose `type` is
  # a union containing `"object"` (`["object", "null"]`) is treated as
  # an object. Field optionality remains expressed by the unions
  # `type: [T, "null"]` that `WithJsonSchema` generates in strict mode.
  module JsonSchemaStrictifier
    def self.strictify(schema : JSON::Any) : JSON::Any
      transform(schema)
    end

    private def self.transform(node : JSON::Any) : JSON::Any
      case raw = node.raw
      when Hash(String, JSON::Any)
        hash = raw.dup
        # array element schema: `{"type":"array","items":{...}}`
        if items = hash["items"]?
          hash["items"] = transform(items)
        end
        # named definitions (targets of `$ref`)
        {"$defs", "definitions"}.each do |key|
          if defs = hash[key]?.try(&.as_h?)
            hash[key] = JSON::Any.new(defs.map { |name, sub| {name, transform(sub)} }.to_h)
          end
        end
        # combinators: each branch is a schema in its own right
        {"anyOf", "oneOf", "allOf"}.each do |key|
          if branches = hash[key]?.try(&.as_a?)
            hash[key] = JSON::Any.new(branches.map { |branch| transform(branch) })
          end
        end
        if object_type?(hash["type"]?)
          if properties = hash["properties"]?.try(&.as_h?)
            hash["properties"] = JSON::Any.new(
              properties.map { |key, sub| {key, transform(sub)} }.to_h
            )
            hash["additionalProperties"] = JSON::Any.new(false)
            hash["required"] = JSON::Any.new(
              properties.keys.map { |key| JSON::Any.new(key) }
            )
          end
        end
        JSON::Any.new(hash)
      else
        node
      end
    end

    # `"object"` or union of types containing `"object"`.
    private def self.object_type?(type : JSON::Any?) : Bool
      return false unless type
      if name = type.as_s?
        name == "object"
      else
        !!type.as_a?.try(&.any? { |member| member.as_s? == "object" })
      end
    end

    # Omission form of Anthropic strict tool use: key-absence-based optionality
    # (partial `required`), without type unions — exactly
    # the form of the official examples (type arrays not being
    # listed in the supported subset). Faithful reciprocal of the strict mode
    # of the generator:
    #
    # - `type: [T, "null"]` → `type: T`, and the field leaves `required`;
    # - `additionalProperties: false` guaranteed on every object (recursive).
    #
    # On a raw schema without unions, only `additionalProperties`
    # are added (existing `required` respected). Both forms are
    # faithful to `from_json` (absent key → nil/default, like `null`).
    def self.omission_form(schema : JSON::Any) : JSON::Any
      omitted(schema)
    end

    private def self.omitted(node : JSON::Any) : JSON::Any
      case raw = node.raw
      when Hash(String, JSON::Any)
        hash = raw.dup
        # Rewrite of the union of the CURRENT NODE FIRST: `["object","null"]`
        # must become "object" before object handling (additionalProperties).
        if (type = hash["type"]?) && (union = type.as_a?)
          base = union.reject { |member| member.as_s? == "null" }
          hash["type"] = base.first if base.size == 1
          # Optional enum: the `null` added by strict mode disappears
          # with the union (optionality via key omission).
          if values = hash["enum"]?.try(&.as_a?)
            hash["enum"] = JSON::Any.new(values.reject { |value| value.raw.nil? })
          end
        end
        if items = hash["items"]?
          hash["items"] = omitted(items)
        end
        if properties = hash["properties"]?.try(&.as_h?)
          # Optional keys detected BEFORE rewriting (null union).
          optional_keys = properties.select { |_, sub| null_union?(sub) }.keys
          hash["properties"] = JSON::Any.new(
            properties.map { |key, sub| {key, omitted(sub)} }.to_h
          )
          if hash["type"]?.try(&.as_s?) == "object"
            hash["additionalProperties"] = JSON::Any.new(false)
            if required = hash["required"]?.try(&.as_a?)
              hash["required"] = JSON::Any.new(
                required.reject { |field| optional_keys.includes?(field.as_s) }
              )
            end
          end
        end
        JSON::Any.new(hash)
      else
        node
      end
    end

    # `true` if the fragment is a union of types including `null`
    # (optionality encoded by the strict generator).
    private def self.null_union?(sub : JSON::Any) : Bool
      return false unless hash = sub.as_h?
      return false unless type = hash["type"]?
      return false unless union = type.as_a?
      union.any? { |member| member.as_s? == "null" }
    end
  end
end
