require "../spec_helper"
require "../support/echo_model"

# Runnable qui trace la config reçue.
class ConfigSpy
  include LangChain::Core::Runnable(Int32, String)

  property received_config : LangChain::Core::RunnableConfig? = nil

  def invoke(input : Int32, config : LangChain::Core::RunnableConfig? = nil) : String
    @received_config = config
    input.to_s
  end
end

# Runnable lent : garde la trace du pic de concurrence observé.
class ConcurrencyProbe
  include LangChain::Core::Runnable(Int32, Int32)

  property peak : Int32 = 0
  @current : Int32 = 0

  def invoke(input : Int32, config : LangChain::Core::RunnableConfig? = nil) : Int32
    @current += 1
    @peak = @current if @current > @peak
    sleep (input % 3).milliseconds # les entrées se terminent dans le désordre
    @current -= 1
    input * 2
  end
end

class BoomError < Exception; end

# Enumerable sans Indexable (vérifie le contrat de `batch`).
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
    raise BoomError.new("entrée #{input} en échec") if input == 2
    "ok#{input}"
  end
end

# Modèle scripté streemant (spécifications du streaming LCEL composé).
require "../support/stream_scripted_model"

describe LangChain::Core::Runnable do
  it "compose `prompt | model | parser` (contrat PromptValue)" do
    prompt = LangChain::Core::PromptTemplate.from_template("Résume : {texte}")
    model = EchoModel.new
    parser = LangChain::Core::StringOutputParser.new

    chain = prompt | model | parser
    chain.invoke({"texte" => "un long article"}).should eq("Résume : un long article")
  end

  it "compose `chat_prompt | model`" do
    chat_prompt = LangChain::Core::ChatPromptTemplate.from_messages([
      {LangChain::Core::MessageRole::System, "Tu traduis vers l'anglais."},
      {LangChain::Core::MessageRole::User, "{texte}"},
    ])
    chain = chat_prompt | EchoModel.new | LangChain::Core::StringOutputParser.new
    result = chain.invoke({"texte" => "bonjour"})
    result.should contain("bonjour")
    result.should contain("anglais")
  end

  it "chaîne des lambdas typés" do
    upcase = LangChain::Core::LambdaRunnable(LangChain::Core::PromptValue, String).new(&.to_string.upcase)
    size = LangChain::Core::LambdaRunnable(String, Int32).new(&.size)
    template = LangChain::Core::PromptTemplate.from_template("Hi {n}")

    chain = template | upcase | size
    chain.invoke({"n" => "raj"}).should eq("HI RAJ".size)
  end

  it "propage la config le long de la chaîne" do
    spy = ConfigSpy.new
    chain = LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i + 1 } | spy
    config = LangChain::Core::RunnableConfig.new(tags: ["recette"])
    chain.invoke(1, config)
    received = spy.received_config
    received.should_not be_nil
    received.not_nil!.tags.should eq(["recette"])
  end

  describe "batch" do
    it "préserve l'ordre malgré des complétions désordonnées" do
      probe = ConcurrencyProbe.new
      probe.batch([3, 1, 2]).should eq([6, 2, 4])
      probe.peak.should be > 1 # bien parallèle
    end

    it "borne la concurrence à max_concurrency" do
      probe = ConcurrencyProbe.new
      probe.batch((1..12).to_a, LangChain::Core::RunnableConfig.new(max_concurrency: 3))
      probe.peak.should be <= 3
    end

    it "accepte un Enumerable pur" do
      LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i }
        .batch(IntStream.new).should eq([1, 2, 3])
    end

    it "propage l'exception à l'appelant sans blocage" do
      flaky = FlakyRunnable.new
      expect_raises(BoomError, /entrée 2/) do
        flaky.batch([1, 2, 3])
      end
    end
  end

  it "LambdaRunnable expose le constructeur ergonomique" do
    runnable = LangChain::Core::LambdaRunnable(Int32, String).new(&.to_s)
    runnable.invoke(42).should eq("42")
  end

  it "stream_channel ferme le canal au lieu de crasher si le flux échoue" do
    # Revue : une exception dans la fiber spawnée tuerait le process
    # (« Unhandled exception in spawn ») — le canal doit juste se fermer.
    model = EchoModel.new # stream lève NotImplementedError
    channel = model.stream_channel([LangChain::Core::HumanMessage.new("x")] of LangChain::Core::Message)

    received = [] of String
    while chunk = channel.receive?
      received << chunk.content
    end
    received.should be_empty # flux interrompu avant tout chunk : fin propre
  end

  describe "streaming LCEL composé" do
    it "repli universel : une émission unique par étape sans sémantique delta" do
      template = LangChain::Core::PromptTemplate.from_template("Hi {n}")
      upcase = LangChain::Core::LambdaRunnable(LangChain::Core::PromptValue, String).new(&.to_string.upcase)
      chain = template | upcase

      received = [] of String
      chain.stream({"n" => "raj"}) { |chunk| received << chunk }
      received.should eq(["HI RAJ"])
    end

    it "chaîne finissant par un modèle : repli documenté (AIMessage complète)" do
      chain = LangChain::Core::PromptTemplate.from_template("{q}") | StreamScriptedModel.new

      received = [] of LangChain::Core::AIMessage
      chain.stream({"q" => "x"}) { |ai| received << ai }
      received.size.should eq(1)
      received.first.content.should eq("Bonjour !")
    end

    it "fast-path delta : (model | parser) livre les tokens au fil de l'eau" do
      chain = StreamScriptedModel.new | LangChain::Core::StringOutputParser.new

      received = [] of String
      chain.stream(LangChain::Core::StringPromptValue.new("q")) { |chunk| received << chunk }
      received.should eq(["Bon", "jour", " !"])
    end

    it "fast-path delta : (prompt | model | parser) relaie à travers le chain amont" do
      prompt = LangChain::Core::PromptTemplate.from_template("Résume : {texte}")
      chain = prompt | StreamScriptedModel.new | LangChain::Core::StringOutputParser.new

      received = [] of String
      chain.stream({"texte" => "article"}) { |chunk| received << chunk }
      received.should eq(["Bon", "jour", " !"]) # deltas préservés malgré le maillon prompt
    end

    it "chaîne non-AIMessage comme producteur : repli silencieux (une émission)" do
      # (prompt | upcase) | un parser ne peut pas exister (types incompatibles),
      # mais (model | upcase) | trailing... → on vérifie le repli du fast-path :
      # upcase (lambda) ne consomme pas de canal → fallback interleave.
      chain = StreamScriptedModel.new | LangChain::Core::LambdaRunnable(LangChain::Core::AIMessage, String).new(&.content.upcase)

      received = [] of String
      chain.stream(LangChain::Core::StringPromptValue.new("q")) { |chunk| received << chunk }
      received.should eq(["BONJOUR !"]) # lambda sans consume_channel : une émission
    end

    it "chaîne comme CONSOMMATEUR : agrège le flux puis streame sa suite" do
      # (model | (upcase | size)) : la sous-chaîne consomme par agrégation,
      # ses maillons internes se dégradent en émissions uniques.
      upcase = LangChain::Core::LambdaRunnable(LangChain::Core::AIMessage, String).new(&.content.upcase)
      size = LangChain::Core::LambdaRunnable(String, Int32).new(&.size)
      chain = StreamScriptedModel.new | (upcase | size)

      received = [] of Int32
      chain.stream(LangChain::Core::StringPromptValue.new("q")) { |n| received << n }
      received.should eq(["BONJOUR !".size])
    end
  end
end
