require "../spec_helper"

module SpecNamespace
  struct NestedReport
    include JSON::Serializable
    include LangChain::Core::WithJsonSchema

    getter title : String
  end
end

# Test type backed by WithJsonSchema (nested schema + nilable + default).
struct ForecastArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter city : String
  getter temp : Int32
  @[JSON::Field(description: "Unit (default Celsius)")]
  getter unit : String = "C"
  getter comment : String?
end

# Nilable nested object (for omission_form).
struct DeliveryAddress
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter city : String
end

struct DeliveryArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter label : String
  getter address : DeliveryAddress?
end

module LangChain::Core
  describe ResponseFormat do
    it "exposes the ergonomic constructors" do
      ResponseFormat.text.text?.should be_true
      ResponseFormat.json_object.json_object?.should be_true

      schema = JSON.parse(%({"type": "object"}))
      format = ResponseFormat.json_schema(schema, name: "weather", strict: false)
      format.json_schema?.should be_true
      format.schema.should eq(schema)
      format.schema_name.should eq("weather")
      format.strict.should be_false
    end

    it "default: name 'response' and strict true" do
      format = ResponseFormat.json_schema(JSON.parse(%({"type": "object"})))
      format.schema_name.should eq("response")
      format.strict.should be_true
    end

    it "rejects JsonSchema without a schema" do
      expect_raises(ArgumentError, /requires a schema/) do
        ResponseFormat.new(ResponseFormat::Kind::JsonSchema)
      end
    end

    it "has structural equality" do
      ResponseFormat.json_object.should eq(ResponseFormat.json_object)
      ResponseFormat.json_object.should_not eq(ResponseFormat.text)
    end

    it "ResponseFormat.for pulls the schema from a WithJsonSchema type" do
      format = ResponseFormat.for(ForecastArgs)
      format.schema_name.should eq("forecast_args")
      format.schema.not_nil!["properties"]["city"]["type"].as_s.should eq("string")
      # strict by default
      format.strict.should be_true
    end

    it "ResponseFormat.for: schema name conforms for a namespaced type" do
      # Review: `my_app::weather` is rejected (OpenAI: ^[a-zA-Z0-9_-]{1,64}$).
      ResponseFormat.for(SpecNamespace::NestedReport).schema_name.should eq("spec_namespace_nested_report")
      ResponseFormat.sanitize_schema_name("my_app::box(int32, string)").should eq("my_app_box_int32_string")
      ResponseFormat.sanitize_schema_name("a" * 80).size.should eq(64)
      ResponseFormat.sanitize_schema_name("::").should eq("response")
    end

    it "ResponseFormat.for generates in strict mode: nilables as null union" do
      schema = ResponseFormat.for(ForecastArgs).schema.not_nil!
      # comment: String? → null union + required
      schema["properties"]["comment"]["type"].as_a.map(&.as_s).should eq(["string", "null"])
      schema["required"].as_a.map(&.as_s).should contain("comment")
      # unit: String = "C" (default) → null union; city (plain) → concrete type
      schema["properties"]["unit"]["type"].as_a.map(&.as_s).should eq(["string", "null"])
      schema["properties"]["city"]["type"].as_s.should eq("string")
    end

    it "ResponseFormat.for with strict: false generates the non-strict schema" do
      schema = ResponseFormat.for(ForecastArgs, strict: false).schema.not_nil!
      schema["additionalProperties"]?.should be_nil
      schema["required"].as_a.map(&.as_s).should eq(["city", "temp"])
    end

    it "strictify is idempotent on an already-strict schema" do
      strict_schema = ResponseFormat.for(ForecastArgs).schema.not_nil!
      JsonSchemaStrictifier.strictify(strict_schema)
        .should eq(ResponseFormat.for(ForecastArgs).schema.not_nil!)
    end
  end

  describe JsonSchemaStrictifier do
    it "makes objects strict (additionalProperties:false + full required)" do
      schema = JSON.parse(%({
        "type": "object",
        "properties": {
          "city": {"type": "string"},
          "temp": {"type": "integer"}
        },
        "required": ["city"]
      }))

      strict = JsonSchemaStrictifier.strictify(schema)
      strict["additionalProperties"].as_bool.should be_false
      strict["required"].as_a.map(&.as_s).should eq(["city", "temp"])
    end

    it "recursively walks nested properties and items" do
      schema = JSON.parse(%({
        "type": "object",
        "properties": {
          "days": {
            "type": "array",
            "items": {
              "type": "object",
              "properties": {"label": {"type": "string"}}
            }
          },
          "source": {"type": "object", "properties": {"url": {"type": "string"}}}
        }
      }))

      strict = JsonSchemaStrictifier.strictify(schema)
      days = strict["properties"]["days"]["items"]
      days["additionalProperties"].as_bool.should be_false
      days["required"].as_a.map(&.as_s).should eq(["label"])

      source = strict["properties"]["source"]
      source["required"].as_a.map(&.as_s).should eq(["url"])
    end

    it "walks $defs, definitions, anyOf/oneOf/allOf and [\"object\", \"null\"] types" do
      # Review: nested objects outside properties/items remained non-
      # strict — OpenAI rejects them (additionalProperties must be false).
      schema = JSON.parse(%({
        "type": "object",
        "properties": {
          "home": {"$ref": "#/$defs/Address"},
          "extra": {"type": ["object", "null"], "properties": {"note": {"type": "string"}}},
          "either": {"anyOf": [{"type": "object", "properties": {"a": {"type": "string"}}}, {"type": "null"}]}
        },
        "$defs": {"Address": {"type": "object", "properties": {"city": {"type": "string"}}}},
        "definitions": {"Legacy": {"type": "object", "properties": {"x": {"type": "integer"}}}}
      }))

      strict = JsonSchemaStrictifier.strictify(schema)
      strict["$defs"]["Address"]["additionalProperties"].as_bool.should be_false
      strict["$defs"]["Address"]["required"].as_a.map(&.as_s).should eq(["city"])
      strict["definitions"]["Legacy"]["additionalProperties"].as_bool.should be_false
      strict["properties"]["extra"]["additionalProperties"].as_bool.should be_false
      strict["properties"]["either"]["anyOf"][0]["additionalProperties"].as_bool.should be_false
      strict["properties"]["either"]["anyOf"][1].should eq(JSON.parse(%({"type": "null"})))
    end

    it "does not touch non-object nodes or objects without properties" do
      schema = JSON.parse(%({"type": "string"}))
      JsonSchemaStrictifier.strictify(schema).should eq(schema)

      empty_obj = JSON.parse(%({"type": "object"}))
      JsonSchemaStrictifier.strictify(empty_obj)["additionalProperties"]?.should be_nil
    end
  end

  describe "JsonSchemaStrictifier.omission_form" do
    it "converts the strict form to the omission form (partial required, no unions)" do
      strict = ResponseFormat.for(ForecastArgs).schema.not_nil!
      omission = JsonSchemaStrictifier.omission_form(strict)

      # unions → plain type
      omission["properties"]["comment"]["type"].as_s.should eq("string")
      omission["properties"]["unit"]["type"].as_s.should eq("string")
      # partial required: only plain fields (nilable/default removed)
      omission["required"].as_a.map(&.as_s).should eq(["city", "temp"])
      # additionalProperties preserved
      omission["additionalProperties"].as_bool.should be_false
    end

    it "on a raw schema: only adds additionalProperties" do
      raw = JSON.parse(%({
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
        "required": ["a"]
      }))
      result = JsonSchemaStrictifier.omission_form(raw)

      result["additionalProperties"].as_bool.should be_false
      result["required"].as_a.map(&.as_s).should eq(["a"])
      result["properties"]["a"]["type"].as_s.should eq("string")
    end

    it "handles nilable nested objects (union → object + additionalProperties)" do
      strict = DeliveryArgs.json_schema(strict: true)
      omission = JsonSchemaStrictifier.omission_form(strict)

      address = omission["properties"]["address"]
      address["type"].as_s.should eq("object")
      address["additionalProperties"].as_bool.should be_false
      omission["required"].as_a.map(&.as_s).should eq(["label"])
    end
  end
end
