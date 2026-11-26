require "../spec_helper"
require "../support/echo_model"

# Handler d'enregistrement : capture tous les événements reçus.
class RecordingHandler < LangChain::Core::CallbackHandler
  getter events = [] of LangChain::Core::RunnableEvent

  def on_event(event : LangChain::Core::RunnableEvent) : Nil
    @events << event
  end
end

# Valeur dont l'`inspect` est compté (coût du traçage).
class InspectCounter
  class_property calls = 0

  def inspect(io : IO) : Nil
    InspectCounter.calls += 1
    io << "InspectCounter"
  end
end

describe "callbacks de cycle de vie LCEL" do
  it "(prompt | model | parser) émet Start/End par stade" do
    handler = RecordingHandler.new
    chain = LangChain::Core::PromptTemplate.from_template("{q}") |
            EchoModel.new |
            LangChain::Core::StringOutputParser.new
    config = LangChain::Core::RunnableConfig.new(callbacks: [handler.as(LangChain::Core::CallbackHandler)])

    chain.invoke({"q" => "bonjour"}, config).should eq("bonjour")

    # 8 événements : `(prompt | model) | parser` est DEUX chaînes imbriquées —
    # la chaîne interne (prompt|model) émet ses propres spans autour de ceux
    # de ses stades (cf. test « arbre de spans »).
    handler.events.size.should eq(8)
    handler.events.map(&.kind).should eq([
      LangChain::Core::RunnableEvent::Kind::Start, # chaîne interne (prompt|model)
      LangChain::Core::RunnableEvent::Kind::Start, # prompt
      LangChain::Core::RunnableEvent::Kind::End,
      LangChain::Core::RunnableEvent::Kind::Start, # modèle
      LangChain::Core::RunnableEvent::Kind::End,
      LangChain::Core::RunnableEvent::Kind::End,   # chaîne interne
      LangChain::Core::RunnableEvent::Kind::Start, # parser
      LangChain::Core::RunnableEvent::Kind::End,
    ])
    handler.events[0].runnable.should contain("Chain")
    handler.events[1].runnable.should eq("LangChain::Core::PromptTemplate")
    handler.events[3].runnable.should eq("EchoModel")
    handler.events[6].runnable.should eq("LangChain::Core::StringOutputParser")
  end

  it "chaînes imbriquées : arbre de spans complet" do
    handler = RecordingHandler.new
    inner = LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i + 1 } |
            LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i * 2 }
    outer = inner | LangChain::Core::LambdaRunnable(Int32, String).new(&.to_s)
    config = LangChain::Core::RunnableConfig.new(callbacks: [handler.as(LangChain::Core::CallbackHandler)])

    outer.invoke(3, config).should eq("8")

    handler.events.size.should eq(8)
    first = handler.events.first
    first.start?.should be_true
    first.runnable.should contain("Chain") # le span ouvrant est la chaîne interne
    handler.events.map(&.kind).should eq([
      LangChain::Core::RunnableEvent::Kind::Start, # Chain interne
      LangChain::Core::RunnableEvent::Kind::Start, # lambda1
      LangChain::Core::RunnableEvent::Kind::End,
      LangChain::Core::RunnableEvent::Kind::Start, # lambda2
      LangChain::Core::RunnableEvent::Kind::End,
      LangChain::Core::RunnableEvent::Kind::End,   # Chain interne
      LangChain::Core::RunnableEvent::Kind::Start, # lambda3
      LangChain::Core::RunnableEvent::Kind::End,
    ])
  end

  it "une erreur de stade émet Error puis se propage" do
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

  it "tags et metadata de la config voyagent sur les événements" do
    handler = RecordingHandler.new
    chain = LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i + 1 } |
            LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i }
    config = LangChain::Core::RunnableConfig.new(
      tags: ["prod", "traçage"],
      metadata: {"run" => "42"},
      callbacks: [handler.as(LangChain::Core::CallbackHandler)]
    )

    chain.invoke(1, config)

    handler.events.size.should eq(4)
    handler.events.each do |event|
      event.tags.should eq(["prod", "traçage"])
      event.metadata.should eq({"run" => "42"})
      event.timestamp.should be_a(Time)
    end
  end

  it "batch : événements pour chaque entrée" do
    handler = RecordingHandler.new
    chain = LangChain::Core::PromptTemplate.from_template("{q}") |
            EchoModel.new |
            LangChain::Core::StringOutputParser.new
    config = LangChain::Core::RunnableConfig.new(callbacks: [handler.as(LangChain::Core::CallbackHandler)])

    chain.batch([{"q" => "a"}, {"q" => "b"}, {"q" => "c"}], config).should eq(["a", "b", "c"])

    handler.events.size.should eq(24) # 8 par entrée (spans de chaîne inclus), sans ordre garanti
  end

  it "Tracer ne lève pas sur chaque kind" do
    tracer = LangChain::Core::Tracer.new
    LangChain::Core::RunnableEvent::Kind.each do |kind|
      event = LangChain::Core::RunnableEvent.new(kind, "Echo",
        input_repr: "x", output_repr: "y",
        error: RuntimeError.new("e"))
      tracer.on_event(event)
    end
  end

  it "sans callbacks : comportement inchangé" do
    chain = LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i + 1 } |
            LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i * 10 }
    chain.invoke(1).should eq(20)                                      # sans config
    chain.invoke(1, LangChain::Core::RunnableConfig.new).should eq(20) # config sans callbacks
  end

  it "ne calcule aucune représentation (inspect) sans callbacks" do
    # Revue : input.inspect / result.inspect étaient évalués à chaque stade,
    # même sans consommateur — coûteux sur des documents volumineux.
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
