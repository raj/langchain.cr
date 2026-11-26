require "../spec_helper"
require "../support/echo_model"
require "../support/stream_scripted_model"

struct WeatherReport
  include JSON::Serializable
  getter city : String
  getter temperature : Int32
end

describe LangChain::Core::StringOutputParser do
  it "retourne le contenu tel quel" do
    parser = LangChain::Core::StringOutputParser.new
    parser.parse("Bonjour").should eq("Bonjour")
    parser.invoke(LangChain::Core::AIMessage.new("coucou")).should eq("coucou")
  end
end

describe LangChain::Core::JsonOutputParser do
  parser = LangChain::Core::JsonOutputParser(WeatherReport).new

  it "parse un JSON direct" do
    report = parser.parse(%({"city": "Paris", "temperature": 20}))
    report.city.should eq("Paris")
    report.temperature.should eq(20)
  end

  it "retire les clôtures Markdown ```json" do
    parser.parse("```json\n{\"city\": \"Lyon\", \"temperature\": 15}\n```").city.should eq("Lyon")
  end

  it "retire les clôtures Markdown sans tag" do
    parser.parse("```\n{\"city\": \"Nice\", \"temperature\": 25}\n```").temperature.should eq(25)
  end

  it "isole le JSON noyé dans du texte" do
    parser.parse(%(Voici la réponse : {"city": "Brest", "temperature": 12} — j'espère que ça aide !)).city.should eq("Brest")
  end

  it "lève OutputParserError sur un JSON invalide" do
    expect_raises(LangChain::Errors::OutputParserError, /non conforme/) do
      parser.parse("ceci n'est pas du json")
    end
  end

  it "parse aussi des tableaux JSON" do
    list_parser = LangChain::Core::JsonOutputParser(Array(Int32)).new
    list_parser.parse(%(Prévisions : [1, 2, 3] fin)).should eq([1, 2, 3])
  end

  it "parse un tableau d'OBJETS (la structure ouverte en premier l'emporte)" do
    # Revue : la branche objet passait en premier → `{...},{...}` invalide.
    list_parser = LangChain::Core::JsonOutputParser(Array(Hash(String, Int32))).new
    list_parser.parse(%([{"a": 1}, {"a": 2}])).should eq([{"a" => 1}, {"a" => 2}])
    list_parser.parse(%(Voici : [{"a": 1}] ok)).should eq([{"a" => 1}])
  end

  it "garde l'objet quand un tableau apparaît à l'intérieur" do
    LangChain::Core::JsonSanitizer.extract(%(Réponse : {"l": [1, 2]} fin)).should eq(%({"l": [1, 2]}))
  end

  it "se compose en fin de chaîne LCEL" do
    # Le modèle factice renvoie le texte du prompt tel quel : on y injecte du JSON.
    prompt = LangChain::Core::PromptTemplate.from_template("{json}")
    chain = prompt | EchoModel.new | LangChain::Core::JsonOutputParser(WeatherReport).new
    chain.invoke({"json" => %({"city": "Nantes", "temperature": 18})}).city.should eq("Nantes")
  end

  describe "protocole delta (consume_channel)" do
    it "StringOutputParser émet chaque delta immédiatement" do
      channel = Channel(LangChain::Core::AIMessageChunk).new
      spawn do
        {"Il fait ", "beau", " !"}.each { |d| channel.send(LangChain::Core::AIMessageChunk.new(d)) }
        channel.close
      end

      received = [] of String
      LangChain::Core::StringOutputParser.new.consume_channel(channel) { |delta| received << delta }
      received.should eq(["Il fait ", "beau", " !"])
    end

    it "JsonOutputParser agrège puis émet UNE fois (JSON partiel imparsable)" do
      model = StreamScriptedModel.new
      model.deltas = [%q({"city": "Par), %q(is", "temperature": 20})]
      chain = model | LangChain::Core::JsonOutputParser(WeatherReport).new

      received = [] of WeatherReport
      chain.stream(LangChain::Core::StringPromptValue.new("x")) { |report| received << report }
      received.size.should eq(1)
      received.first.city.should eq("Paris")
      received.first.temperature.should eq(20)
    end

    it "normalise un agrégat invalide en OutputParserError" do
      model = StreamScriptedModel.new
      model.deltas = ["pas du tout", " du JSON"]
      chain = model | LangChain::Core::JsonOutputParser(WeatherReport).new

      expect_raises(LangChain::Errors::OutputParserError, /non conforme/) do
        chain.stream(LangChain::Core::StringPromptValue.new("x")) { |report| }
      end
    end
  end
end
