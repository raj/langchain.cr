require "../spec_helper"
require "../support/echo_model"
require "../support/stream_scripted_model"

struct WeatherReport
  include JSON::Serializable
  getter city : String
  getter temperature : Int32
end

describe LangChain::Core::StringOutputParser do
  it "returns the content as-is" do
    parser = LangChain::Core::StringOutputParser.new
    parser.parse("Hello").should eq("Hello")
    parser.invoke(LangChain::Core::AIMessage.new("hey")).should eq("hey")
  end
end

describe LangChain::Core::JsonOutputParser do
  parser = LangChain::Core::JsonOutputParser(WeatherReport).new

  it "parses direct JSON" do
    report = parser.parse(%({"city": "Paris", "temperature": 20}))
    report.city.should eq("Paris")
    report.temperature.should eq(20)
  end

  it "strips Markdown ```json fences" do
    parser.parse("```json\n{\"city\": \"Lyon\", \"temperature\": 15}\n```").city.should eq("Lyon")
  end

  it "strips untagged Markdown fences" do
    parser.parse("```\n{\"city\": \"Nice\", \"temperature\": 25}\n```").temperature.should eq(25)
  end

  it "isolates JSON embedded in text" do
    parser.parse(%(Here is the answer: {"city": "Brest", "temperature": 12} — I hope that helps!)).city.should eq("Brest")
  end

  it "raises OutputParserError on invalid JSON" do
    expect_raises(LangChain::Errors::OutputParserError, /JSON-compliant/) do
      parser.parse("this is not json")
    end
  end

  it "also parses JSON arrays" do
    list_parser = LangChain::Core::JsonOutputParser(Array(Int32)).new
    list_parser.parse(%(Forecast: [1, 2, 3] end)).should eq([1, 2, 3])
  end

  it "parses an array of OBJECTS (the first opened structure wins)" do
    # Review: the object branch came first → invalid `{...},{...}`.
    list_parser = LangChain::Core::JsonOutputParser(Array(Hash(String, Int32))).new
    list_parser.parse(%([{"a": 1}, {"a": 2}])).should eq([{"a" => 1}, {"a" => 2}])
    list_parser.parse(%(Here: [{"a": 1}] ok)).should eq([{"a" => 1}])
  end

  it "keeps the object when an array appears inside it" do
    LangChain::Core::JsonSanitizer.extract(%(Answer: {"l": [1, 2]} end)).should eq(%({"l": [1, 2]}))
  end

  it "composes at the end of an LCEL chain" do
    # The fake model returns the prompt text as-is: inject JSON into it.
    prompt = LangChain::Core::PromptTemplate.from_template("{json}")
    chain = prompt | EchoModel.new | LangChain::Core::JsonOutputParser(WeatherReport).new
    chain.invoke({"json" => %({"city": "Nantes", "temperature": 18})}).city.should eq("Nantes")
  end

  describe "delta protocol (consume_channel)" do
    it "StringOutputParser emits each delta immediately" do
      channel = Channel(LangChain::Core::AIMessageChunk).new
      spawn do
        {"It is ", "nice", " !"}.each { |d| channel.send(LangChain::Core::AIMessageChunk.new(d)) }
        channel.close
      end

      received = [] of String
      LangChain::Core::StringOutputParser.new.consume_channel(channel) { |delta| received << delta }
      received.should eq(["It is ", "nice", " !"])
    end

    it "JsonOutputParser aggregates then emits ONCE (partial JSON is unparseable)" do
      model = StreamScriptedModel.new
      model.deltas = [%q({"city": "Par), %q(is", "temperature": 20})]
      chain = model | LangChain::Core::JsonOutputParser(WeatherReport).new

      received = [] of WeatherReport
      chain.stream(LangChain::Core::StringPromptValue.new("x")) { |report| received << report }
      received.size.should eq(1)
      received.first.city.should eq("Paris")
      received.first.temperature.should eq(20)
    end

    it "normalizes an invalid aggregate into OutputParserError" do
      model = StreamScriptedModel.new
      model.deltas = ["not json", " at all"]
      chain = model | LangChain::Core::JsonOutputParser(WeatherReport).new

      expect_raises(LangChain::Errors::OutputParserError, /JSON-compliant/) do
        chain.stream(LangChain::Core::StringPromptValue.new("x")) { |report| }
      end
    end
  end
end
