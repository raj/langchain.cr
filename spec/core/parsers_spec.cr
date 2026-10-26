require "../spec_helper"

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

  it "se compose en fin de chaîne LCEL" do
    # Le modèle factice renvoie le texte du prompt tel quel : on y injecte du JSON.
    prompt = LangChain::Core::PromptTemplate.from_template("{json}")
    model = EchoModelForParsers.new
    chain = prompt | model | LangChain::Core::JsonOutputParser(WeatherReport).new
    chain.invoke({"json" => %({"city": "Nantes", "temperature": 18})}).city.should eq("Nantes")
  end
end

# Modèle factice local (répond le prompt en clair).
class EchoModelForParsers < LangChain::Core::BaseChatModel
  def invoke(input : LangChain::Core::PromptValue, config : LangChain::Core::RunnableConfig? = nil) : LangChain::Core::AIMessage
    LangChain::Core::AIMessage.new(input.to_string)
  end

  def stream(messages : Array(LangChain::Core::Message), &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    raise NotImplementedError.new("stream non supporté")
  end

  def bind_tools(tools : Array(LangChain::Core::Tool)) : LangChain::Core::BaseChatModel
    self
  end
end
