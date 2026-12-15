require "../spec_helper"
require "../support/echo_model"

# Recording handler: captures every received event.
class RecordingHandler < LangChain::Core::CallbackHandler
  getter events = [] of LangChain::Core::RunnableEvent

  def on_event(event : LangChain::Core::RunnableEvent) : Nil
    @events << event
  end
end

# Value whose `inspect` is counted (tracing cost).
class InspectCounter
  class_property calls = 0

  def inspect(io : IO) : Nil
    InspectCounter.calls += 1
    io << "InspectCounter"
  end
end

describe "LCEL lifecycle callbacks" do
  it "(prompt | model | parser) emits Start/End per stage" do
    handler = RecordingHandler.new
    chain = LangChain::Core::PromptTemplate.from_template("{q}") |
            EchoModel.new |
            LangChain::Core::StringOutputParser.new
    config = LangChain::Core::RunnableConfig.new(callbacks: [handler.as(LangChain::Core::CallbackHandler)])

    chain.invoke({"q" => "hello"}, config).should eq("hello")

    # 8 events: `(prompt | model) | parser` is TWO nested chains —
    # the inner chain (prompt|model) emits its own spans around those
    # of its stages (see "span tree" test).
    handler.events.size.should eq(8)
    handler.events.map(&.kind).should eq([
      LangChain::Core::RunnableEvent::Kind::Start, # inner chain (prompt|model)
      LangChain::Core::RunnableEvent::Kind::Start, # prompt
      LangChain::Core::RunnableEvent::Kind::End,
      LangChain::Core::RunnableEvent::Kind::Start, # model
      LangChain::Core::RunnableEvent::Kind::End,
      LangChain::Core::RunnableEvent::Kind::End,   # inner chain
      LangChain::Core::RunnableEvent::Kind::Start, # parser
      LangChain::Core::RunnableEvent::Kind::End,
    ])
    handler.events[0].runnable.should contain("Chain")
    handler.events[1].runnable.should eq("LangChain::Core::PromptTemplate")
    handler.events[3].runnable.should eq("EchoModel")
    handler.events[6].runnable.should eq("LangChain::Core::StringOutputParser")
  end

  it "nested chains: full span tree" do
    handler = RecordingHandler.new
    inner = LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i + 1 } |
            LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i * 2 }
    outer = inner | LangChain::Core::LambdaRunnable(Int32, String).new(&.to_s)
    config = LangChain::Core::RunnableConfig.new(callbacks: [handler.as(LangChain::Core::CallbackHandler)])

    outer.invoke(3, config).should eq("8")

    handler.events.size.should eq(8)
    first = handler.events.first
    first.start?.should be_true
    first.runnable.should contain("Chain") # the opening span is the inner chain
    handler.events.map(&.kind).should eq([
      LangChain::Core::RunnableEvent::Kind::Start, # inner Chain
      LangChain::Core::RunnableEvent::Kind::Start, # lambda1
      LangChain::Core::RunnableEvent::Kind::End,
      LangChain::Core::RunnableEvent::Kind::Start, # lambda2
      LangChain::Core::RunnableEvent::Kind::End,
      LangChain::Core::RunnableEvent::Kind::End,   # inner Chain
      LangChain::Core::RunnableEvent::Kind::Start, # lambda3
      LangChain::Core::RunnableEvent::Kind::End,
    ])
  end

  it "a stage error emits Error then propagates" do
    handler = RecordingHandler.new
    faulty = LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| raise RuntimeError.new("boom") }
    chain = LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i } | faulty
    config = LangChain::Core::RunnableConfig.new(callbacks: [handler.as(LangChain::Core::CallbackHandler)])

    expect_raises(RuntimeError, "boom") do
      chain.invoke(1, config)
    end

    errors = handler.events.select(&.error?)
    errors.size.should eq(1)
    errors.first.error.not_nil!.message.should eq("boom")
    errors.first.runnable.should contain("LambdaRunnable")
  end

  it "config tags and metadata travel on the events" do
    handler = RecordingHandler.new
    chain = LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i + 1 } |
            LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i }
    config = LangChain::Core::RunnableConfig.new(
      tags: ["prod", "tracing"],
      metadata: {"run" => "42"},
      callbacks: [handler.as(LangChain::Core::CallbackHandler)]
    )

    chain.invoke(1, config)

    handler.events.size.should eq(4)
    handler.events.each do |event|
      event.tags.should eq(["prod", "tracing"])
      event.metadata.should eq({"run" => "42"})
      event.timestamp.should be_a(Time)
    end
  end

  it "batch: events for each entry" do
    handler = RecordingHandler.new
    chain = LangChain::Core::PromptTemplate.from_template("{q}") |
            EchoModel.new |
            LangChain::Core::StringOutputParser.new
    config = LangChain::Core::RunnableConfig.new(callbacks: [handler.as(LangChain::Core::CallbackHandler)])

    chain.batch([{"q" => "a"}, {"q" => "b"}, {"q" => "c"}], config).should eq(["a", "b", "c"])

    handler.events.size.should eq(24) # 8 per entry (chain spans included), no guaranteed order
  end

  it "Tracer does not raise on any kind" do
    tracer = LangChain::Core::Tracer.new
    LangChain::Core::RunnableEvent::Kind.each do |kind|
      event = LangChain::Core::RunnableEvent.new(kind, "Echo",
        input_repr: "x", output_repr: "y",
        error: RuntimeError.new("e"))
      tracer.on_event(event)
    end
  end

  it "without callbacks: behavior unchanged" do
    chain = LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i + 1 } |
            LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i * 10 }
    chain.invoke(1).should eq(20)                                      # without config
    chain.invoke(1, LangChain::Core::RunnableConfig.new).should eq(20) # config without callbacks
  end

  it "computes no representation (inspect) without callbacks" do
    # Review: input.inspect / result.inspect were evaluated at every stage,
    # even without a consumer — costly on large documents.
    chain = LangChain::Core::LambdaRunnable(InspectCounter, InspectCounter).new { |c| c } |
            LangChain::Core::LambdaRunnable(InspectCounter, InspectCounter).new { |c| c }
    InspectCounter.calls = 0
    chain.invoke(InspectCounter.new, LangChain::Core::RunnableConfig.new)
    InspectCounter.calls.should eq(0)

    config = LangChain::Core::RunnableConfig.new(callbacks: [RecordingHandler.new.as(LangChain::Core::CallbackHandler)])
    chain.invoke(InspectCounter.new, config)
    InspectCounter.calls.should be > 0
  end
end
