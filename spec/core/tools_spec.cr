require "../spec_helper"
require "../support/echo_model"
require "../support/scripted_chat_model"

struct CalculatorArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter a : Int32
  @[JSON::Field(description: "Second number to add")]
  getter b : Int32
end

class CalculatorTool < LangChain::Core::TypedTool(CalculatorArgs)
  def name : String
    "calculator"
  end

  def description : String
    "Adds two numbers together."
  end

  def execute(args : CalculatorArgs) : String
    (args.a + args.b).to_s
  end
end

struct SearchArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter query : String
  getter limit : Int32 = 5
  getter verbose : Bool?
end

class SearchTool < LangChain::Core::TypedTool(SearchArgs)
  def name : String
    "search"
  end

  def description : String
    "Document search."
  end

  def execute(args : SearchArgs) : String
    "#{args.query} (#{args.limit}, verbose=#{args.verbose.inspect})"
  end
end

struct Address
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter city : String
end

# NILABLE nested: in strict mode, the object must be unioned with null.
struct ShipmentArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter label : String
  getter address : Address?
end

struct PersonArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter name : String
  getter address : Address
end

class ExplodingTool < LangChain::Core::Tool
  def name : String
    "boom"
  end

  def description : String
    "Always fails."
  end

  def parameters_schema : JSON::Any
    JSON.parse(%q({"type": "object", "properties": {}}))
  end

  def call(args_json : String) : String
    raise RuntimeError.new("kaboom")
  end
end

enum Priority
  Low
  HighUrgent
end

struct OptionalPriorityArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter priority : Priority?
end

struct TaggedArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  @[JSON::Field(key: "userName", description: "Displayed name")]
  getter user_name : String
  @[JSON::Field(ignore: true)]
  getter cache : String = "internal"
  @[JSON::Field(ignore_deserialize: true)]
  getter computed : Int32 = 0
  getter tags : Array(String)
  getter matrix : Array(Array(Float64))?
  getter stops : Array(Address)
  getter priority : Priority
end

struct WeatherReport
  include JSON::Serializable
  getter city : String
  getter temperature : Int32
end

# Echo model accepting the native format constraint (records the received format).
class NativeEchoModel < EchoModel
  property last_format : LangChain::Core::ResponseFormat?

  def with_response_format(format : LangChain::Core::ResponseFormat) : LangChain::Core::BaseChatModel
    @last_format = format
    self
  end
end

# Scripted model accepting the native constraint (records the received messages).
class NativeScriptedModel < ScriptedChatModel
  def with_response_format(format : LangChain::Core::ResponseFormat) : LangChain::Core::BaseChatModel
    self
  end
end

module LangChain::Core
  describe WithJsonSchema do
    it "generates an object schema with typed properties" do
      schema = CalculatorArgs.json_schema
      schema["type"].as_s.should eq("object")

      a = schema["properties"]["a"]
      a["type"].as_s.should eq("integer")

      b = schema["properties"]["b"]
      b["type"].as_s.should eq("integer")
      b["description"].as_s.should eq("Second number to add")
    end

    it "marks only mandatory ivars as required" do
      schema = SearchArgs.json_schema
      required = schema["required"].as_a.map(&.as_s)
      required.should contain("query")
      required.should_not contain("limit")   # default value
      required.should_not contain("verbose") # nilable
    end

    it "maps Bool and leaves unmapped types as a free schema" do
      schema = SearchArgs.json_schema
      schema["properties"]["verbose"]["type"].as_s.should eq("boolean")
    end

    it "recursively generates nested schemas" do
      schema = PersonArgs.json_schema
      address = schema["properties"]["address"]
      address["type"].as_s.should eq("object")
      address["properties"]["city"]["type"].as_s.should eq("string")
      schema["required"].as_a.map(&.as_s).should contain("address")
    end
  end

  describe "WithJsonSchema — fidelity to JSON::Serializable" do
    it "uses the JSON key from @[JSON::Field(key:)] rather than the ivar name" do
      schema = TaggedArgs.json_schema
      schema["properties"]["userName"]["type"].as_s.should eq("string")
      schema["properties"]["userName"]["description"].as_s.should eq("Displayed name")
      schema["properties"]["user_name"]?.should be_nil
      schema["required"].as_a.map(&.as_s).should contain("userName")
    end

    it "omits ignore / ignore_deserialize fields (never read by from_json)" do
      props = TaggedArgs.json_schema(strict: true)["properties"].as_h
      props.has_key?("cache").should be_false
      props.has_key?("computed").should be_false
    end

    it "describes array elements (items), recursively" do
      props = TaggedArgs.json_schema["properties"]
      props["tags"]["items"]["type"].as_s.should eq("string")
      props["matrix"]["items"]["type"].as_s.should eq("array")
      props["matrix"]["items"]["items"]["type"].as_s.should eq("number")
      stops = props["stops"]["items"]
      stops["type"].as_s.should eq("object")
      stops["properties"]["city"]["type"].as_s.should eq("string")
    end

    it "propagates strict mode to objects in arrays" do
      props = TaggedArgs.json_schema(strict: true)["properties"]
      props["stops"]["items"]["additionalProperties"].as_bool.should be_false
      props["matrix"]["type"].as_a.map(&.as_s).should eq(["array", "null"])
    end

    it "maps an enum to string + enum (to_json form)" do
      priority = TaggedArgs.json_schema["properties"]["priority"]
      priority["type"].as_s.should eq("string")
      priority["enum"].as_a.map(&.as_s).should eq(["low", "high_urgent"])
    end

    it "strict: an optional enum allows null in enum (not only in type)" do
      # Review: `type: ["string","null"]` but `enum` without null → null forbidden.
      priority = OptionalPriorityArgs.json_schema(strict: true)["properties"]["priority"]
      priority["type"].as_a.map(&.as_s).should eq(["string", "null"])
      priority["enum"].as_a.map(&.raw).should eq(["low", "high_urgent", nil])
      # non-strict: unchanged
      OptionalPriorityArgs.json_schema["properties"]["priority"]["enum"].as_a.size.should eq(2)
      # omission form (Anthropic): null removed along with the union
      omitted = LangChain::Core::JsonSchemaStrictifier.omission_form(OptionalPriorityArgs.json_schema(strict: true))
      omitted["properties"]["priority"]["enum"].as_a.map(&.raw).should eq(["low", "high_urgent"])
      OptionalPriorityArgs.from_json(%({"priority": null})).priority.should be_nil
    end

    it "round-trip: JSON conforming to the schema deserializes" do
      args = TaggedArgs.from_json(%({"userName": "raj", "tags": ["a"], "stops": [{"city": "Lyon"}],
                                     "priority": "high_urgent", "matrix": [[1.5]]}))
      args.user_name.should eq("raj")
      args.priority.should eq(Priority::HighUrgent)
      args.stops.first.city.should eq("Lyon")
    end
  end

  describe "WithJsonSchema strict mode" do
    it "unions nilables and defaults with null, requires all fields" do
      schema = SearchArgs.json_schema(strict: true)

      schema["additionalProperties"].as_bool.should be_false
      required = schema["required"].as_a.map(&.as_s)
      required.should contain("query")   # already required
      required.should contain("limit")   # default: now required
      required.should contain("verbose") # nilable: now required

      # nilable (Bool?) and default (Int32 = 5): union with null — from_json
      # accepts null in both cases (nil / default preserved).
      schema["properties"]["verbose"]["type"].as_a.map(&.as_s).should eq(["boolean", "null"])
      schema["properties"]["limit"]["type"].as_a.map(&.as_s).should eq(["integer", "null"])
      # plain field: no union (null would make from_json fail)
      schema["properties"]["query"]["type"].as_s.should eq("string")
    end

    it "propagates strict mode to required nested objects" do
      schema = PersonArgs.json_schema(strict: true)
      address = schema["properties"]["address"]
      address["type"].as_s.should eq("object") # required: no union
      address["additionalProperties"].as_bool.should be_false
      address["required"].as_a.map(&.as_s).should eq(["city"])
    end

    it "unions a nilable nested object with null" do
      schema = ShipmentArgs.json_schema(strict: true)
      address = schema["properties"]["address"]
      address["type"].as_a.map(&.as_s).should eq(["object", "null"])
      address["additionalProperties"].as_bool.should be_false
      schema["required"].as_a.map(&.as_s).should contain("address")

      # round-trip: the union reflects from_json's real capabilities
      ShipmentArgs.from_json(%({"label": "parcel", "address": null})).address.should be_nil
      ShipmentArgs.from_json(%({"label": "parcel"})).address.should be_nil
    end

    it "round-trip: null accepted for nilable/default, rejected for a plain field" do
      parsed = SearchArgs.from_json(%({"query": "x", "limit": null, "verbose": null}))
      parsed.limit.should eq(5) # null → default preserved
      parsed.verbose.should be_nil

      expect_raises(JSON::SerializableError) do
        SearchArgs.from_json(%({"query": null})) # plain field: null forbidden
      end
    end

    it "leaves non-strict mode strictly unchanged (without argument)" do
      schema = SearchArgs.json_schema
      schema["additionalProperties"]?.should be_nil
      schema["required"].as_a.map(&.as_s).should eq(["query"])
      schema["properties"]["verbose"]["type"].as_s.should eq("boolean")
    end
  end

  describe ToolChoice do
    it "exposes the ergonomic constructors" do
      ToolChoice.auto.kind.should eq(ToolChoice::Kind::Auto)
      ToolChoice.none.kind.should eq(ToolChoice::Kind::None)
      ToolChoice.required.kind.should eq(ToolChoice::Kind::Required)
    end

    it "forces a name for the Tool variant" do
      choice = ToolChoice.tool("get_weather")
      choice.tool?.should be_true
      choice.tool_name.should eq("get_weather")
    end

    it "has structural equality" do
      ToolChoice.tool("a").should eq(ToolChoice.tool("a"))
      ToolChoice.tool("a").should_not eq(ToolChoice.tool("b"))
      ToolChoice.auto.should_not eq(ToolChoice.required)
    end

    it "rejects Tool without a name or with an empty name" do
      expect_raises(ArgumentError, /requires a tool name/) do
        ToolChoice.new(ToolChoice::Kind::Tool)
      end
      expect_raises(ArgumentError, /non-empty tool name/) do
        ToolChoice.new(ToolChoice::Kind::Tool, "")
      end
    end

    it "carries the disable_parallel_tool_use flag via the factories" do
      choice = ToolChoice.auto(disable_parallel_tool_use: true)
      choice.auto?.should be_true
      choice.disable_parallel_tool_use.should be_true

      ToolChoice.required(disable_parallel_tool_use: true).disable_parallel_tool_use.should be_true
      ToolChoice.tool("echo", disable_parallel_tool_use: true).disable_parallel_tool_use.should be_true

      # default: flag disabled
      ToolChoice.required.disable_parallel_tool_use.should be_false
      ToolChoice.tool("echo").disable_parallel_tool_use.should be_false
    end

    it "structurally distinguishes two choices differing only by the flag" do
      ToolChoice.auto.should_not eq(ToolChoice.auto(disable_parallel_tool_use: true))
      ToolChoice.auto(disable_parallel_tool_use: true)
        .should eq(ToolChoice.auto(disable_parallel_tool_use: true))
    end

    it "rejects None + disable_parallel_tool_use (contradiction)" do
      expect_raises(ArgumentError, /contradictory/) do
        ToolChoice.new(ToolChoice::Kind::None, disable_parallel_tool_use: true)
      end
    end
  end

  describe TypedTool do
    it "exposes the full OpenAI schema" do
      tool = CalculatorTool.new
      schema = tool.to_openai_schema
      schema["type"].as_s.should eq("function")
      schema["function"]["name"].as_s.should eq("calculator")
      schema["function"]["description"].as_s.should eq("Adds two numbers together.")
      schema["function"]["parameters"]["properties"]["a"]["type"].as_s.should eq("integer")
    end

    it "deserializes the arguments and executes" do
      CalculatorTool.new.call(%({"a": 2, "b": 40})).should eq("42")
      SearchTool.new.call(%({"query": "crystal", "verbose": true}))
        .should eq("crystal (5, verbose=true)")
    end

    it "raises ToolExecutionError on invalid arguments" do
      expect_raises(Errors::ToolExecutionError, /Invalid arguments for tool 'calculator'/) do
        CalculatorTool.new.call(%({"a": "not an int", "b": 1}))
      end
    end

    it "also wraps missing required fields (JSON::SerializableError)" do
      # Review: `from_json("{}")` raises SerializableError, not ParseException.
      expect_raises(Errors::ToolExecutionError, /Invalid arguments for tool 'calculator'/) do
        CalculatorTool.new.call(%({}))
      end
    end

    it "does not blame the model for a JSON error raised INSIDE execute" do
      tool = TypedLambdaTool(SearchArgs).new("api", "Calls an API") do |_|
        JSON.parse("{broken api response") # error internal to the tool
        "never"
      end
      error = expect_raises(JSON::ParseException) { tool.call(%({"query": "x"})) }
      error.message.not_nil!.should_not contain("Invalid arguments")
    end

    it "supports TypedLambdaTool via DSL" do
      tool = TypedLambdaTool(SearchArgs).new("quick_search", "Quick search") do |args|
        "result: #{args.query}"
      end
      tool.name.should eq("quick_search")
      tool.call(%({"query": "crystal-lang"})).should eq("result: crystal-lang")
    end

    it "generates the TypedLambdaTool schema (inherited macro regression)" do
      # TypedTool's `macro inherited` block materializes parameters_schema
      # in each concrete subclass — without it, generic dispatch
      # fails ("no overload matches #parameters_schema"). This spec
      # pins the behavior (see typed_tool.cr).
      tool = TypedLambdaTool(SearchArgs).new("quick_search", "Quick search") do |args|
        args.query
      end
      tool.parameters_schema["properties"]["query"]["type"].as_s.should eq("string")
      tool.to_openai_schema["function"]["parameters"]["required"]
        .as_a.map(&.as_s).should contain("query")
    end

    it "supports direct LambdaTool" do
      tool = LambdaTool.new("raw_tool", "Raw tool") do |raw|
        "echo: #{raw}"
      end
      tool.call(%({"hello": "world"})).should eq("echo: {\"hello\": \"world\"}")
    end
  end

  describe "strict tools" do
    it "strict TypedTool: parameters_schema in strict mode" do
      tool = SearchTool.new
      tool.strict = true
      tool.strict?.should be_true

      schema = tool.parameters_schema
      schema["additionalProperties"].as_bool.should be_false
      schema["properties"]["verbose"]["type"].as_a.map(&.as_s).should eq(["boolean", "null"])
      schema["required"].as_a.map(&.as_s).should contain("verbose")
    end

    it "non-strict TypedTool: schema and flag unchanged (no wire impact)" do
      tool = SearchTool.new
      tool.strict?.should be_false
      schema = tool.parameters_schema
      schema["additionalProperties"]?.should be_nil
      schema["properties"]["verbose"]["type"].as_s.should eq("boolean")
    end

    it "to_openai_schema only emits function.strict when the flag is set" do
      SearchTool.new.to_openai_schema["function"].as_h["strict"]?.should be_nil

      tool = SearchTool.new
      tool.strict = true
      tool.to_openai_schema["function"].as_h["strict"].as_bool.should be_true
    end

    it "TypedLambdaTool accepts strict: as a named parameter" do
      tool = TypedLambdaTool(SearchArgs).new("quick_search", "Search", strict: true) do |args|
        args.query
      end
      tool.strict?.should be_true
      tool.parameters_schema["additionalProperties"].as_bool.should be_false
    end

    it "LambdaTool carries the flag (raw schema: author's responsibility)" do
      tool = LambdaTool.new("raw", "Raw tool", strict: true) { |raw| raw }
      tool.strict?.should be_true
    end
  end

  describe ToolRegistry do
    it "registers, looks up and executes" do
      registry = ToolRegistry.new
      registry.register(CalculatorTool.new).register(SearchTool.new)

      registry.size.should eq(2)
      registry.has_tool?("calculator").should be_true
      registry["search"].should be_a(SearchTool)
      registry.execute("calculator", %({"a": 20, "b": 22})).should eq("42")
    end

    it "raises ToolNotFoundError for an unknown tool" do
      expect_raises(Errors::ToolNotFoundError, /Tool not found: mystery/) do
        ToolRegistry.new.execute("mystery", "{}")
      end
    end

    it "normalizes execution errors into ToolExecutionError" do
      registry = ToolRegistry.new.register(ExplodingTool.new)
      expect_raises(Errors::ToolExecutionError, /kaboom/) do
        registry.execute("boom", "{}")
      end
    end
  end

  describe StructuredOutputRunnable do
    it "extracts a domain type at the end of an LCEL chain" do
      prompt = PromptTemplate.from_template("{json}")
      structured = StructuredOutputRunnable(WeatherReport).new(EchoModel.new)
      chain = prompt | structured

      report = chain.invoke({"json" => %({"city": "Paris", "temperature": 20})})
      report.city.should eq("Paris")
      report.temperature.should eq(20)
    end

    it "sanitizes Markdown fences" do
      structured = StructuredOutputRunnable(WeatherReport).new(EchoModel.new)
      value = StringPromptValue.new("```json\n{\"city\": \"Lyon\", \"temperature\": 15}\n```")
      structured.invoke(value).city.should eq("Lyon")
    end

    it "raises OutputParserError on a non-conforming response" do
      structured = StructuredOutputRunnable(WeatherReport).new(EchoModel.new)
      expect_raises(Errors::OutputParserError, /is not a valid .*/) do
        structured.invoke(StringPromptValue.new("I don't speak JSON"))
      end
    end
  end

  describe "native StructuredOutputRunnable" do
    it "delegates the constraint to the API and parses directly" do
      model = NativeEchoModel.new
      structured = StructuredOutputRunnable(SearchArgs).new(model, native: true)

      result = structured.invoke(StringPromptValue.new(%({"query": "crystal"})))
      result.query.should eq("crystal")

      format = model.last_format.not_nil!
      format.json_schema?.should be_true
      format.schema.not_nil!["properties"]["query"]["type"].as_s.should eq("string")
    end

    it "does NOT inject a system instruction (JSON is guaranteed by the API)" do
      model = NativeScriptedModel.new([Core::AIMessage.new(%({"query": "films"}))])
      structured = StructuredOutputRunnable(SearchArgs).new(model, native: true)

      structured.invoke(StringPromptValue.new("list the films")).query.should eq("films")
      model.calls.first.size.should eq(1) # just the user message
    end

    it "raises NotImplementedError if the model does not support response_format" do
      structured = StructuredOutputRunnable(SearchArgs).new(EchoModel.new, native: true)
      expect_raises(NotImplementedError, /response_format/) do
        structured.invoke(StringPromptValue.new("{}"))
      end
    end

    it "stays lenient: the sanitizer catches residual Markdown fences" do
      model = NativeEchoModel.new
      structured = StructuredOutputRunnable(SearchArgs).new(model, native: true)

      result = structured.invoke(StringPromptValue.new("```json\n{\"query\": \"ok\"}\n```"))
      result.query.should eq("ok")
    end
  end

  describe "StructuredOutputRunnable repair" do
    it "repairs an invalid first response by feeding back the error" do
      model = ScriptedChatModel.new([
        AIMessage.new("I don't speak JSON"),
        AIMessage.new(%({"city": "Paris", "temperature": 20})),
      ])
      structured = StructuredOutputRunnable(WeatherReport).new(model, repair_attempts: 2)

      structured.invoke(StringPromptValue.new("x")).city.should eq("Paris")

      # The 2nd call carries the faulty response followed by the parsing feedback.
      second_call = model.calls[1].map(&.content)
      second_call.should contain("I don't speak JSON")
      second_call.join(" ").should match(/is not a valid .*WeatherReport.*/)
    end

    it "negative repair_attempts → ArgumentError (no more infinite loop)" do
      model = ScriptedChatModel.new([AIMessage.new("invalid")])
      expect_raises(ArgumentError, /repair_attempts/) do
        StructuredOutputRunnable(WeatherReport).new(model, repair_attempts: -1)
      end
    end

    it "repair_attempts: 0 → immediate failure" do
      model = ScriptedChatModel.new([AIMessage.new("I don't speak JSON")])
      structured = StructuredOutputRunnable(WeatherReport).new(model, repair_attempts: 0)

      expect_raises(Errors::OutputParserError, /attempt/) do
        structured.invoke(StringPromptValue.new("x"))
      end
      model.calls.size.should eq(1)
    end

    it "exhausts attempts → OutputParserError mentioning exhaustion" do
      model = ScriptedChatModel.new([
        AIMessage.new("invalid 1"),
        AIMessage.new("invalid 2"),
        AIMessage.new("invalid 3"),
      ])
      structured = StructuredOutputRunnable(WeatherReport).new(model, repair_attempts: 2)

      expect_raises(Errors::OutputParserError, /attempt/) do
        structured.invoke(StringPromptValue.new("x"))
      end
      model.calls.size.should eq(3)
    end

    it "native mode: repair works too" do
      model = NativeScriptedModel.new([
        AIMessage.new("not json"),
        AIMessage.new(%({"query": "ok"})),
      ])
      structured = StructuredOutputRunnable(SearchArgs).new(model, native: true, repair_attempts: 2)

      structured.invoke(StringPromptValue.new("list")).query.should eq("ok")
      model.calls.size.should eq(2)
    end

    it "native mode: repair does not modify the caller's prompt" do
      # Review: `to_messages` exposed the internal array of the ChatPromptValue,
      # to which the repair loop added its messages.
      model = NativeScriptedModel.new([
        AIMessage.new("not json"),
        AIMessage.new(%({"query": "ok"})),
      ])
      prompt = ChatPromptValue.new([HumanMessage.new("list").as(Message)])
      StructuredOutputRunnable(SearchArgs).new(model, native: true).invoke(prompt)
      prompt.messages.size.should eq(1)
    end

    it "the final error message carries the cause" do
      # city: String receives 42 → the parsing error mentions the type.
      model = ScriptedChatModel.new([AIMessage.new(%({"city": 42}))])
      structured = StructuredOutputRunnable(WeatherReport).new(model, repair_attempts: 0)

      error = expect_raises(Errors::OutputParserError, /attempt/) do
        structured.invoke(StringPromptValue.new("x"))
      end
      error.message.not_nil!.should contain("WeatherReport")
      error.message.not_nil!.should match(/was Int/)
    end
  end
end
