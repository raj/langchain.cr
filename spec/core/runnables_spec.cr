require "../spec_helper"
require "../support/echo_model"

# Modèle streamant un appel d'outil fragmenté + usage sur le message final.
class ToolStreamModel < LangChain::Core::BaseChatModel
  FINAL = LangChain::Core::AIMessage.new(
    "",
    [LangChain::Core::ToolCall.new("call_1", "meteo", %({"ville":"Paris"}))],
    LangChain::Core::TokenUsage.new(3, 4, 7))

  def invoke(input : LangChain::Core::PromptValue,
             config : LangChain::Core::RunnableConfig? = nil) : LangChain::Core::AIMessage
    FINAL
  end

  def stream(messages : Array(LangChain::Core::Message), config : LangChain::Core::RunnableConfig? = nil,
             &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    yield LangChain::Core::AIMessageChunk.new("", [LangChain::Core::ToolCallChunk.new(0, "call_1", "meteo", %({"ville"))])
    yield LangChain::Core::AIMessageChunk.new("", [LangChain::Core::ToolCallChunk.new(0, nil, nil, %(:"Paris"}))])
    FINAL
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    self
  end
end

# Modèle à flux LONG (bien plus que le buffer du canal) signalant la fin de
# sa fiber productrice — specs de l'interruption d'un stream.
class LongStreamModel < LangChain::Core::BaseChatModel
  getter finished = Channel(Nil).new(1)

  def invoke(input : LangChain::Core::PromptValue,
             config : LangChain::Core::RunnableConfig? = nil) : LangChain::Core::AIMessage
    LangChain::Core::AIMessage.new("x")
  end

  def stream(messages : Array(LangChain::Core::Message), config : LangChain::Core::RunnableConfig? = nil,
             &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    200.times { |i| yield LangChain::Core::AIMessageChunk.new("t#{i} ") }
    LangChain::Core::AIMessage.new("fin")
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

    it "accepte des résultats nil légitimes (sortie nilable)" do
      # Revue : nil servait aussi de marqueur « case vide » → NilAssertionError.
      runnable = LangChain::Core::LambdaRunnable(String, String?).new { |s| s.empty? ? nil : s }
      runnable.batch(["", "a", ""]).should eq([nil, "a", nil])
    end

    it "rejette max_concurrency < 1 au lieu de bloquer indéfiniment" do
      runnable = LangChain::Core::LambdaRunnable(Int32, Int32).new { |i| i }
      config = LangChain::Core::RunnableConfig.new(max_concurrency: 0)
      expect_raises(ArgumentError, /max_concurrency/) { runnable.batch([1], config) }
    end
  end

  it "LambdaRunnable expose le constructeur ergonomique" do
    runnable = LangChain::Core::LambdaRunnable(Int32, String).new(&.to_s)
    runnable.invoke(42).should eq("42")
  end

  it "stream_channel transmet l'échec du flux au consommateur sans crasher la fiber" do
    # Revue : une exception relancée dans la fiber spawnée tuerait le
    # process (« Unhandled exception in spawn ») ; mais l'avaler ferait
    # passer l'échec pour une fin normale. Elle est relancée côté
    # consommateur, à la fin du flux.
    model = EchoModel.new # stream lève NotImplementedError
    channel = model.stream_channel([LangChain::Core::HumanMessage.new("x")] of LangChain::Core::Message)

    received = [] of String
    expect_raises(NotImplementedError) do
      while chunk = channel.receive?
        received << chunk.content
      end
    end
    received.should be_empty # flux interrompu avant tout chunk
  end

  it "stream_channel livre les fragments émis AVANT de relancer l'erreur d'origine" do
    model = FailingStreamModel.new(deltas: ["Bon", "jour"])
    channel = model.stream_channel([LangChain::Core::HumanMessage.new("x")] of LangChain::Core::Message)

    received = [] of String
    expect_raises(LangChain::Errors::AuthenticationError, /clé invalide/) do
      while chunk = channel.receive?
        received << chunk.content
      end
    end
    received.should eq(["Bon", "jour"])
  end

  it "stream_channel termine normalement (receive? → nil) quand le flux réussit" do
    channel = StreamScriptedModel.new.stream_channel(
      [LangChain::Core::HumanMessage.new("x")] of LangChain::Core::Message)
    received = [] of String
    while chunk = channel.receive?
      received << chunk.content
    end
    received.should eq(["Bon", "jour", " !"])
    channel.as(LangChain::Core::ChunkChannel).error.should be_nil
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

    it "chaîne CONSOMMATRICE : le message agrégé garde tool_calls et usage (comme invoke)" do
      # Revue : consume_channel reconstruisait AIMessage.new(content) —
      # tool_calls et usage perdus en stream, présents en invoke.
      describe_msg = ->(m : LangChain::Core::AIMessage) {
        calls = m.tool_calls.try(&.map { |tc| "#{tc.id}:#{tc.function.name}#{tc.function.arguments}" })
        "#{calls.try(&.join(","))}|#{m.usage.try(&.total_tokens)}"
      }
      summary = LangChain::Core::LambdaRunnable(LangChain::Core::AIMessage, String).new { |m| describe_msg.call(m) }
      wrap = LangChain::Core::LambdaRunnable(String, Array(String)).new { |text| [text] }
      chain = ToolStreamModel.new | (summary | wrap)

      streamed = [] of Array(String)
      chain.stream(LangChain::Core::StringPromptValue.new("q")) { |s| streamed << s }
      expected = [%(call_1:meteo{"ville":"Paris"}|7)]
      streamed.should eq([expected])
      chain.invoke(LangChain::Core::StringPromptValue.new("q")).should eq(expected)
    end

    it "stream_channel émet un fragment terminal portant usage" do
      channel = ToolStreamModel.new.stream_channel([LangChain::Core::HumanMessage.new("q")] of LangChain::Core::Message)
      chunks = [] of LangChain::Core::AIMessageChunk
      while chunk = channel.receive?
        chunks << chunk
      end
      chunks.last.usage.try(&.total_tokens).should eq(7)
      chunks.last.content.should eq("")
      chunks.reduce { |a, b| a + b }.to_message.tool_calls.not_nil!.size.should eq(1)
    end

    it "repli : un maillon aval reçoit la valeur COMPLÈTE, une seule fois" do
      # Revue : après un StringOutputParser (deltas), le maillon aval
      # s'exécutait une fois PAR TOKEN (`| size` → [3, 4, 2]).
      calls = 0
      size = LangChain::Core::LambdaRunnable(String, Int32).new do |text|
        calls += 1
        text.size
      end
      chain = (StreamScriptedModel.new | LangChain::Core::StringOutputParser.new) | size
      prompt = LangChain::Core::StringPromptValue.new("q")

      received = [] of Int32
      chain.stream(prompt) { |n| received << n }
      received.should eq(["Bonjour !".size])
      calls.should eq(1)
      chain.invoke(prompt).should eq(received.first)
    end

    it "interrompre un stream par exception libère la fiber productrice" do
      # Revue : le canal n'était jamais fermé — producteur bloqué à vie en
      # émission (avec, pour un vrai modèle, une connexion HTTP du pool).
      model = LongStreamModel.new
      chain = model | LangChain::Core::StringOutputParser.new

      expect_raises(StopStream) do
        chain.stream(LangChain::Core::StringPromptValue.new("q")) { |_| raise StopStream.new }
      end
      select
      when model.finished.receive
      when timeout(2.seconds)
        fail "fiber productrice toujours bloquée après l'interruption"
      end
    end

    it "chaîne HOMOGÈNE (String → String) : se streame (plus de récursion d'inlining)" do
      # Revue : `lambda(String, String) | lambda(String, String)` — `stream`
      # ne compilait pas (« recursive block expansion »).
      up = LangChain::Core::LambdaRunnable(String, String).new(&.upcase)
      bang = LangChain::Core::LambdaRunnable(String, String).new { |text| text + "!" }

      received = [] of String
      (up | bang).stream("a") { |chunk| received << chunk }
      ((up | bang) | bang).stream("b") { |chunk| received << chunk }
      (up | (bang | bang)).stream("c") { |chunk| received << chunk }
      received.should eq(["A!", "B!!", "C!!"])
      ((up | bang) | (bang | up)).invoke("d").should eq("D!!")
    end

    it "dispatch correct entre maillons de même signature (parser puis lambda)" do
      # Bug compilateur contourné (cf. Chain) : après `model | parser`, une
      # `model | lambda(AIMessage, String)` dispatchait la lambda comme le
      # parser — invoke rendait "Bonjour !" au lieu de "BONJOUR !".
      parsed = StreamScriptedModel.new | LangChain::Core::StringOutputParser.new
      shouted = StreamScriptedModel.new | LangChain::Core::LambdaRunnable(LangChain::Core::AIMessage, String).new(&.content.upcase)
      prompt = LangChain::Core::StringPromptValue.new("q")

      parsed.invoke(prompt).should eq("Bonjour !")
      shouted.invoke(prompt).should eq("BONJOUR !")
      received = [] of String
      shouted.stream(prompt) { |chunk| received << chunk }
      parsed.stream(prompt) { |chunk| received << chunk }
      received.should eq(["BONJOUR !", "Bon", "jour", " !"])
    end

    describe "propagation des erreurs du flux" do
      # Revue : l'échec du producteur était avalé dans la fiber — le
      # consommateur voyait une fin de flux normale (0 chunk, aucune exception).

      it "(prompt | model | StringOutputParser) relance l'erreur d'origine après les deltas émis" do
        prompt = LangChain::Core::PromptTemplate.from_template("{q}")
        chain = prompt | FailingStreamModel.new(deltas: ["Bon", "jour"]) | LangChain::Core::StringOutputParser.new

        received = [] of String
        expect_raises(LangChain::Errors::AuthenticationError, /clé invalide/) do
          chain.stream({"q" => "x"}) { |chunk| received << chunk }
        end
        received.should eq(["Bon", "jour"]) # les deltas déjà livrés restent valides
      end

      it "(model | JsonOutputParser) relance l'erreur d'API, pas une OutputParserError trompeuse" do
        chain = FailingStreamModel.new | LangChain::Core::JsonOutputParser(Hash(String, Int32)).new

        expect_raises(LangChain::Errors::AuthenticationError) do
          chain.stream(LangChain::Core::StringPromptValue.new("q")) { |_| }
        end
      end

      it "chaîne consommatrice (model | (lambda | lambda)) relance aussi l'erreur" do
        upcase = LangChain::Core::LambdaRunnable(LangChain::Core::AIMessage, String).new(&.content.upcase)
        size = LangChain::Core::LambdaRunnable(String, Int32).new(&.size)
        chain = FailingStreamModel.new(deltas: ["x"]) | (upcase | size)

        received = [] of Int32
        expect_raises(LangChain::Errors::AuthenticationError) do
          chain.stream(LangChain::Core::StringPromptValue.new("q")) { |n| received << n }
        end
        received.should be_empty # agrégat partiel jamais émis comme résultat
      end
    end
  end
end
