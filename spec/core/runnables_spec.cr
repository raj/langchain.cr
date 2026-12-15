require "../spec_helper"
require "../support/echo_model"

# Model streaming a fragmented tool call + usage on the final message.
class ToolStreamModel < LangChain::Core::BaseChatModel
  FINAL = LangChain::Core::AIMessage.new(
    "",
    [LangChain::Core::ToolCall.new("call_1", "weather", %({"city":"Paris"}))],
    LangChain::Core::TokenUsage.new(3, 4, 7))

  def invoke(input : LangChain::Core::PromptValue,
             config : LangChain::Core::RunnableConfig? = nil) : LangChain::Core::AIMessage
    FINAL
  end

  def stream(messages : Array(LangChain::Core::Message), config : LangChain::Core::RunnableConfig? = nil,
             &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    yield LangChain::Core::AIMessageChunk.new("", [LangChain::Core::ToolCallChunk.new(0, "call_1", "weather", %({"city"))])
    yield LangChain::Core::AIMessageChunk.new("", [LangChain::Core::ToolCallChunk.new(0, nil, nil, %(:"Paris"}))])
    FINAL
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    self
  end
end

# LONG-stream model (well beyond the channel buffer) signaling the end of
# its producing fiber — stream interruption specs.
class LongStreamModel < LangChain::Core::BaseChatModel
  getter finished = Channel(Nil).new(1)

  def invoke(input : LangChain::Core::PromptValue,
             config : LangChain::Core::RunnableConfig? = nil) : LangChain::Core::AIMessage
    LangChain::Core::AIMessage.new("x")
  end

  def stream(messages : Array(LangChain::Core::Message), config : LangChain::Core::RunnableConfig? = nil,
             &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    200.times { |i| yield LangChain::Core::AIMessageChunk.new("t#{i} ") }
    LangChain::Core::AIMessage.new("end")
  ensure
    @finished.send(nil)
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    self
  end
end

class StopStream < Exception
end

# Runnable that records the received config.
class ConfigSpy
  include LangChain::Core::Runnable(Int32, String)

  property received_config : LangChain::Core::RunnableConfig? = nil

  def invoke(input : Int32, config : LangChain::Core::RunnableConfig? = nil) : String
    @received_config = config
    input.to_s
  end
end

# Slow runnable: keeps track of the observed concurrency peak.
class ConcurrencyProbe
  include LangChain::Core::Runnable(Int32, Int32)

  property peak : Int32 = 0
  @current : Int32 = 0

  def invoke(input : Int32, config : LangChain::Core::RunnableConfig? = nil) : Int32
    @current += 1
    @peak = @current if @current > @peak
    sleep (input % 3).milliseconds # inputs finish out of order
    @current -= 1
    input * 2
  end
end

class BoomError < Exception; end

# Enumerable without Indexable (checks the `batch` contract).
class IntStream
  include Enumerable(Int32)

  def each(&block : Int32 ->) : Nil
    yield 1
    yield 2
    yield 3
  end
end

class FlakyRunnable
  include LangChain::Core::Runnable(Int32, String)

  def invoke(input : Int32, config : LangChain::Core::RunnableConfig? = nil) : String
    raise BoomError.new("input #{input} failed") if input == 2
    "ok#{input}"
  end
end

# Scripted streaming model (composed LCEL streaming specs).
require "../support/stream_scripted_model"

describe LangChain::Core::Runnable do
  it "composes `prompt | model | parser` (PromptValue contract)" do
    prompt = LangChain::Core::PromptTemplate.from_template("Summarize: {text}")
    model = EchoModel.new
    parser = LangChain::Core::StringOutputParser.new

    chain = prompt | model | parser
    chain.invoke({"text" => "a long article"}).should eq("Summarize: a long article")
  end

  it "composes `chat_prompt | model`" do
    chat_prompt = LangChain::Core::ChatPromptTemplate.from_messages([
      {LangChain::Core::MessageRole::System, "You translate into English."},
      {LangChain::Core::MessageRole::User, "{text}"},
    ])
    chain = chat_prompt | EchoModel.new | LangChain::Core::StringOutputParser.new
    result = chain.invoke({"text" => "hello"})
    result.should contain("hello")
    result.should contain("English")
  end

  it "chains typed lambdas" do
    upcase = LangChain::Core::LambdaRunnable(LangChain::Core::PromptValue, String).new(&.to_string.upcase)
    size = LangChain::Core::LambdaRunnable(String, Int32).new(&.size)
    template = LangChain::Core::PromptTemplate.from_template("Hi {n}")

    chain = template | upcase | size
    chain.invoke({"n" => "raj"}).should eq("HI RAJ".size)
  end

  it "propagates config along the chain" do
    spy = ConfigSpy.new
    chain = LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i + 1 } | spy
    config = LangChain::Core::RunnableConfig.new(tags: ["recipe"])
    chain.invoke(1, config)
    received = spy.received_config
    received.should_not be_nil
    received.not_nil!.tags.should eq(["recipe"])
  end

  describe "batch" do
    it "preserves order despite out-of-order completions" do
      probe = ConcurrencyProbe.new
      probe.batch([3, 1, 2]).should eq([6, 2, 4])
      probe.peak.should be > 1 # truly parallel
    end

    it "bounds concurrency to max_concurrency" do
      probe = ConcurrencyProbe.new
      probe.batch((1..12).to_a, LangChain::Core::RunnableConfig.new(max_concurrency: 3))
      probe.peak.should be <= 3
    end

    it "accepts a plain Enumerable" do
      LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i }
        .batch(IntStream.new).should eq([1, 2, 3])
    end

    it "propagates the exception to the caller without blocking" do
      flaky = FlakyRunnable.new
      expect_raises(BoomError, /input 2 failed/) do
        flaky.batch([1, 2, 3])
      end
    end

    it "accepts legitimate nil results (nilable output)" do
      # Review: nil also served as an "empty slot" marker → NilAssertionError.
      runnable = LangChain::Core::LambdaRunnable(String, String?).new { |s| s.empty? ? nil : s }
      runnable.batch(["", "a", ""]).should eq([nil, "a", nil])
    end

    it "rejects max_concurrency < 1 instead of blocking forever" do
      runnable = LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i }
      config = LangChain::Core::RunnableConfig.new(max_concurrency: 0)
      expect_raises(ArgumentError, /max_concurrency/) { runnable.batch([1], config) }
    end
  end

  it "LambdaRunnable exposes the ergonomic constructor" do
    runnable = LangChain::Core::LambdaRunnable(Int32, String).new(&.to_s)
    runnable.invoke(42).should eq("42")
  end

  it "stream_channel forwards stream failure to the consumer without crashing the fiber" do
    # Review: an exception re-raised in the spawned fiber would kill the
    # process ("Unhandled exception in spawn"); but swallowing it would
    # pass the failure off as a normal end. It is re-raised on the
    # consumer side, at the end of the stream.
    model = EchoModel.new # stream raises NotImplementedError
    channel = model.stream_channel([LangChain::Core::HumanMessage.new("x")] of LangChain::Core::Message)

    received = [] of String
    expect_raises(NotImplementedError) do
      while chunk = channel.receive?
        received << chunk.content
      end
    end
    received.should be_empty # stream cut off before any chunk
  end

  it "stream_channel delivers fragments emitted BEFORE re-raising the original error" do
    model = FailingStreamModel.new(deltas: ["Hel", "lo"])
    channel = model.stream_channel([LangChain::Core::HumanMessage.new("x")] of LangChain::Core::Message)

    received = [] of String
    expect_raises(LangChain::Errors::AuthenticationError, /invalid key/) do
      while chunk = channel.receive?
        received << chunk.content
      end
    end
    received.should eq(["Hel", "lo"])
  end

  it "stream_channel ends normally (receive? → nil) when the stream succeeds" do
    channel = StreamScriptedModel.new.stream_channel(
      [LangChain::Core::HumanMessage.new("x")] of LangChain::Core::Message)
    received = [] of String
    while chunk = channel.receive?
      received << chunk.content
    end
    received.should eq(["Hel", "lo", " !"])
    channel.as(LangChain::Core::ChunkChannel).error.should be_nil
  end

  describe "composed LCEL streaming" do
    it "universal fallback: a single emission per stage without delta semantics" do
      template = LangChain::Core::PromptTemplate.from_template("Hi {n}")
      upcase = LangChain::Core::LambdaRunnable(LangChain::Core::PromptValue, String).new(&.to_string.upcase)
      chain = template | upcase

      received = [] of String
      chain.stream({"n" => "raj"}) { |chunk| received << chunk }
      received.should eq(["HI RAJ"])
    end

    it "chain ending with a model: documented fallback (complete AIMessage)" do
      chain = LangChain::Core::PromptTemplate.from_template("{q}") | StreamScriptedModel.new

      received = [] of LangChain::Core::AIMessage
      chain.stream({"q" => "x"}) { |ai| received << ai }
      received.size.should eq(1)
      received.first.content.should eq("Hello !")
    end

    it "delta fast-path: (model | parser) delivers tokens as they flow" do
      chain = StreamScriptedModel.new | LangChain::Core::StringOutputParser.new

      received = [] of String
      chain.stream(LangChain::Core::StringPromptValue.new("q")) { |chunk| received << chunk }
      received.should eq(["Hel", "lo", " !"])
    end

    it "delta fast-path: (prompt | model | parser) relays through the upstream chain" do
      prompt = LangChain::Core::PromptTemplate.from_template("Summarize: {text}")
      chain = prompt | StreamScriptedModel.new | LangChain::Core::StringOutputParser.new

      received = [] of String
      chain.stream({"text" => "article"}) { |chunk| received << chunk }
      received.should eq(["Hel", "lo", " !"]) # deltas preserved despite the prompt link
    end

    it "non-AIMessage chain as producer: silent fallback (single emission)" do
      # (prompt | upcase) | a parser cannot exist (incompatible types),
      # but (model | upcase) | trailing... → check the fast-path fallback:
      # upcase (lambda) does not consume a channel → interleave fallback.
      chain = StreamScriptedModel.new | LangChain::Core::LambdaRunnable(LangChain::Core::AIMessage, String).new(&.content.upcase)

      received = [] of String
      chain.stream(LangChain::Core::StringPromptValue.new("q")) { |chunk| received << chunk }
      received.should eq(["HELLO !"]) # lambda without consume_channel: single emission
    end

    it "chain as CONSUMER: aggregates the stream then streams its continuation" do
      # (model | (upcase | size)): the sub-chain consumes by aggregation,
      # its internal links degrade to single emissions.
      upcase = LangChain::Core::LambdaRunnable(LangChain::Core::AIMessage, String).new(&.content.upcase)
      size = LangChain::Core::LambdaRunnable(String, Int32).new(&.size)
      chain = StreamScriptedModel.new | (upcase | size)

      received = [] of Int32
      chain.stream(LangChain::Core::StringPromptValue.new("q")) { |n| received << n }
      received.should eq(["HELLO !".size])
    end

    it "CONSUMING chain: the aggregated message keeps tool_calls and usage (like invoke)" do
      # Review: consume_channel rebuilt AIMessage.new(content) —
      # tool_calls and usage lost in stream, present in invoke.
      describe_msg = ->(m : LangChain::Core::AIMessage) {
        calls = m.tool_calls.try(&.map { |tc| "#{tc.id}:#{tc.function.name}#{tc.function.arguments}" })
        "#{calls.try(&.join(","))}|#{m.usage.try(&.total_tokens)}"
      }
      summary = LangChain::Core::LambdaRunnable(LangChain::Core::AIMessage, String).new { |m| describe_msg.call(m) }
      wrap = LangChain::Core::LambdaRunnable(String, Array(String)).new { |text| [text] }
      chain = ToolStreamModel.new | (summary | wrap)

      streamed = [] of Array(String)
      chain.stream(LangChain::Core::StringPromptValue.new("q")) { |s| streamed << s }
      expected = [%(call_1:weather{"city":"Paris"}|7)]
      streamed.should eq([expected])
      chain.invoke(LangChain::Core::StringPromptValue.new("q")).should eq(expected)
    end

    it "stream_channel emits a terminal fragment carrying usage" do
      channel = ToolStreamModel.new.stream_channel([LangChain::Core::HumanMessage.new("q")] of LangChain::Core::Message)
      chunks = [] of LangChain::Core::AIMessageChunk
      while chunk = channel.receive?
        chunks << chunk
      end
      chunks.last.usage.try(&.total_tokens).should eq(7)
      chunks.last.content.should eq("")
      chunks.reduce { |a, b| a + b }.to_message.tool_calls.not_nil!.size.should eq(1)
    end

    it "fallback: a downstream link receives the COMPLETE value, exactly once" do
      # Review: after a StringOutputParser (deltas), the downstream link
      # ran once PER TOKEN (`| size` → [3, 4, 2]).
      calls = 0
      size = LangChain::Core::LambdaRunnable(String, Int32).new do |text|
        calls += 1
        text.size
      end
      chain = (StreamScriptedModel.new | LangChain::Core::StringOutputParser.new) | size
      prompt = LangChain::Core::StringPromptValue.new("q")

      received = [] of Int32
      chain.stream(prompt) { |n| received << n }
      received.should eq(["Hello !".size])
      calls.should eq(1)
      chain.invoke(prompt).should eq(received.first)
    end

    it "interrupting a stream via exception frees the producer fiber" do
      # Review: the channel was never closed — producer blocked forever
      # emitting (with, for a real model, an HTTP connection from the pool).
      model = LongStreamModel.new
      chain = model | LangChain::Core::StringOutputParser.new

      expect_raises(StopStream) do
        chain.stream(LangChain::Core::StringPromptValue.new("q")) { |_| raise StopStream.new }
      end
      select
      when model.finished.receive
      when timeout(2.seconds)
        fail "producer fiber still blocked after interruption"
      end
    end

    it "HOMOGENEOUS (String → String) chain: streams (no more inlining recursion)" do
      # Review: `lambda(String, String) | lambda(String, String)` — `stream`
      # did not compile ("recursive block expansion").
      up = LangChain::Core::LambdaRunnable(String, String).new(&.upcase)
      bang = LangChain::Core::LambdaRunnable(String, String).new { |text| text + "!" }

      received = [] of String
      (up | bang).stream("a") { |chunk| received << chunk }
      ((up | bang) | bang).stream("b") { |chunk| received << chunk }
      (up | (bang | bang)).stream("c") { |chunk| received << chunk }
      received.should eq(["A!", "B!!", "C!!"])
      ((up | bang) | (bang | up)).invoke("d").should eq("D!!")
    end

    it "correct dispatch between links of the same signature (parser then lambda)" do
      # Compiler bug worked around (see Chain): after `model | parser`, a
      # `model | lambda(AIMessage, String)` dispatched the lambda as the
      # parser — invoke returned "Hello !" instead of "HELLO !".
      parsed = StreamScriptedModel.new | LangChain::Core::StringOutputParser.new
      shouted = StreamScriptedModel.new | LangChain::Core::LambdaRunnable(LangChain::Core::AIMessage, String).new(&.content.upcase)
      prompt = LangChain::Core::StringPromptValue.new("q")

      parsed.invoke(prompt).should eq("Hello !")
      shouted.invoke(prompt).should eq("HELLO !")
      received = [] of String
      shouted.stream(prompt) { |chunk| received << chunk }
      parsed.stream(prompt) { |chunk| received << chunk }
      received.should eq(["HELLO !", "Hel", "lo", " !"])
    end

    describe "stream error propagation" do
      # Review: producer failure was swallowed in the fiber — the
      # consumer saw a normal stream end (0 chunks, no exception).

      it "(prompt | model | StringOutputParser) re-raises the original error after emitted deltas" do
        prompt = LangChain::Core::PromptTemplate.from_template("{q}")
        chain = prompt | FailingStreamModel.new(deltas: ["Hel", "lo"]) | LangChain::Core::StringOutputParser.new

        received = [] of String
        expect_raises(LangChain::Errors::AuthenticationError, /invalid key/) do
          chain.stream({"q" => "x"}) { |chunk| received << chunk }
        end
        received.should eq(["Hel", "lo"]) # already-delivered deltas remain valid
      end

      it "(model | JsonOutputParser) re-raises the API error, not a misleading OutputParserError" do
        chain = FailingStreamModel.new | LangChain::Core::JsonOutputParser(Hash(String, Int32)).new

        expect_raises(LangChain::Errors::AuthenticationError) do
          chain.stream(LangChain::Core::StringPromptValue.new("q")) { |_| }
        end
      end

      it "consuming chain (model | (lambda | lambda)) also re-raises the error" do
        upcase = LangChain::Core::LambdaRunnable(LangChain::Core::AIMessage, String).new(&.content.upcase)
        size = LangChain::Core::LambdaRunnable(String, Int32).new(&.size)
        chain = FailingStreamModel.new(deltas: ["x"]) | (upcase | size)

        received = [] of Int32
        expect_raises(LangChain::Errors::AuthenticationError) do
          chain.stream(LangChain::Core::StringPromptValue.new("q")) { |n| received << n }
        end
        received.should be_empty # partial aggregate never emitted as a result
      end
    end
  end
end
