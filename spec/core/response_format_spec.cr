require "../spec_helper"

module SpecNamespace
  struct NestedReport
    include JSON::Serializable
    include LangChain::Core::WithJsonSchema

    getter title : String
  end
end

# Type d'essai adossé à WithJsonSchema (schéma imbriqué + nilable + défaut).
struct ForecastArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter city : String
  getter temp : Int32
  @[JSON::Field(description: "Unité (défaut Celsius)")]
  getter unit : String = "C"
  getter comment : String?
end

# Objet imbriqué nilable (pour omission_form).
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
    it "expose les constructeurs ergonomiques" do
      ResponseFormat.text.text?.should be_true
      ResponseFormat.json_object.json_object?.should be_true

      schema = JSON.parse(%({"type": "object"}))
      format = ResponseFormat.json_schema(schema, name: "meteo", strict: false)
      format.json_schema?.should be_true
      format.schema.should eq(schema)
      format.schema_name.should eq("meteo")
      format.strict.should be_false
    end

    it "défaut : nom 'response' et strict true" do
      format = ResponseFormat.json_schema(JSON.parse(%({"type": "object"})))
      format.schema_name.should eq("response")
      format.strict.should be_true
    end

    it "rejette JsonSchema sans schéma" do
      expect_raises(ArgumentError, /exige un schéma/) do
        ResponseFormat.new(ResponseFormat::Kind::JsonSchema)
      end
    end

    it "possède l'égalité structurelle" do
      ResponseFormat.json_object.should eq(ResponseFormat.json_object)
      ResponseFormat.json_object.should_not eq(ResponseFormat.text)
    end

    it "ResponseFormat.for tire le schéma d'un type WithJsonSchema" do
      format = ResponseFormat.for(ForecastArgs)
      format.schema_name.should eq("forecast_args")
      format.schema.not_nil!["properties"]["city"]["type"].as_s.should eq("string")
      # strict par défaut
      format.strict.should be_true
    end

    it "ResponseFormat.for : nom de schéma conforme pour un type namespacé" do
      # Revue : `my_app::weather` est refusé (OpenAI : ^[a-zA-Z0-9_-]{1,64}$).
      ResponseFormat.for(SpecNamespace::NestedReport).schema_name.should eq("spec_namespace_nested_report")
      ResponseFormat.sanitize_schema_name("my_app::box(int32, string)").should eq("my_app_box_int32_string")
      ResponseFormat.sanitize_schema_name("a" * 80).size.should eq(64)
      ResponseFormat.sanitize_schema_name("::").should eq("response")
    end

    it "ResponseFormat.for génère en mode strict : nilables en union null" do
      schema = ResponseFormat.for(ForecastArgs).schema.not_nil!
      # comment : String? → union null + requis
      schema["properties"]["comment"]["type"].as_a.map(&.as_s).should eq(["string", "null"])
      schema["required"].as_a.map(&.as_s).should contain("comment")
      # unit : String = "C" (défaut) → union null ; city (pur) → type concret
      schema["properties"]["unit"]["type"].as_a.map(&.as_s).should eq(["string", "null"])
      schema["properties"]["city"]["type"].as_s.should eq("string")
    end

    it "ResponseFormat.for strict: false génère le schéma non strict" do
      schema = ResponseFormat.for(ForecastArgs, strict: false).schema.not_nil!
      schema["additionalProperties"]?.should be_nil
      schema["required"].as_a.map(&.as_s).should eq(["city", "temp"])
    end

    it "strictify est idempotent sur un schéma déjà strict" do
      strict_schema = ResponseFormat.for(ForecastArgs).schema.not_nil!
      JsonSchemaStrictifier.strictify(strict_schema)
        .should eq(ResponseFormat.for(ForecastArgs).schema.not_nil!)
    end
  end

  describe JsonSchemaStrictifier do
    it "rend les objets stricts (additionalProperties:false + required complet)" do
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

    it "parcourt récursivement propriétés et items imbriqués" do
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

    it "parcourt $defs, definitions, anyOf/oneOf/allOf et les types [\"object\", \"null\"]" do
      # Revue : les objets imbriqués hors properties/items restaient non
      # stricts — refus OpenAI (additionalProperties must be false).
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

    it "ne touche pas les nœuds non-objets ni les objets sans propriétés" do
      schema = JSON.parse(%({"type": "string"}))
      JsonSchemaStrictifier.strictify(schema).should eq(schema)

      empty_obj = JSON.parse(%({"type": "object"}))
      JsonSchemaStrictifier.strictify(empty_obj)["additionalProperties"]?.should be_nil
    end
  end

  describe "JsonSchemaStrictifier.omission_form" do
    it "convertit la forme strict en forme à omission (required partiel, sans unions)" do
      strict = ResponseFormat.for(ForecastArgs).schema.not_nil!
      omission = JsonSchemaStrictifier.omission_form(strict)

      # unions → type simple
      omission["properties"]["comment"]["type"].as_s.should eq("string")
      omission["properties"]["unit"]["type"].as_s.should eq("string")
      # required partiel : seuls les champs purs (nilable/défaut sortis)
      omission["required"].as_a.map(&.as_s).should eq(["city", "temp"])
      # additionalProperties conservé
      omission["additionalProperties"].as_bool.should be_false
    end

    it "sur un schéma brut : ajoute seulement additionalProperties" do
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

    it "traite les objets imbriqués nilables (union → object + additionalProperties)" do
      strict = DeliveryArgs.json_schema(strict: true)
      omission = JsonSchemaStrictifier.omission_form(strict)

      address = omission["properties"]["address"]
      address["type"].as_s.should eq("object")
      address["additionalProperties"].as_bool.should be_false
      omission["required"].as_a.map(&.as_s).should eq(["label"])
    end
  end
end
