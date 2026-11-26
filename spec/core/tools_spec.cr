require "../spec_helper"
require "../support/echo_model"
require "../support/scripted_chat_model"

struct CalculatorArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter a : Int32
  @[JSON::Field(description: "Second nombre à additionner")]
  getter b : Int32
end

class CalculatorTool < LangChain::Core::TypedTool(CalculatorArgs)
  def name : String
    "calculator"
  end

  def description : String
    "Additionne deux nombres."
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
    "Recherche documentaire."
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

# Imbriqué NILABLE : en mode strict, l'objet doit être unionné avec null.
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
    "Échoue systématiquement."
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

  @[JSON::Field(key: "userName", description: "Nom affiché")]
  getter user_name : String
  @[JSON::Field(ignore: true)]
  getter cache : String = "interne"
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

# Modèle echo acceptant la contrainte de format natif (trace le format reçu).
class NativeEchoModel < EchoModel
  property last_format : LangChain::Core::ResponseFormat?

  def with_response_format(format : LangChain::Core::ResponseFormat) : LangChain::Core::BaseChatModel
    @last_format = format
    self
  end
end

# Modèle scripté acceptant la contrainte natif (trace les messages reçus).
class NativeScriptedModel < ScriptedChatModel
  def with_response_format(format : LangChain::Core::ResponseFormat) : LangChain::Core::BaseChatModel
    self
  end
end

module LangChain::Core
  describe WithJsonSchema do
    it "génère un schéma object avec propriétés typées" do
      schema = CalculatorArgs.json_schema
      schema["type"].as_s.should eq("object")

      a = schema["properties"]["a"]
      a["type"].as_s.should eq("integer")

      b = schema["properties"]["b"]
      b["type"].as_s.should eq("integer")
      b["description"].as_s.should eq("Second nombre à additionner")
    end

    it "marque required uniquement les ivar obligatoires" do
      schema = SearchArgs.json_schema
      required = schema["required"].as_a.map(&.as_s)
      required.should contain("query")
      required.should_not contain("limit")   # valeur par défaut
      required.should_not contain("verbose") # nilable
    end

    it "mappe Bool et laisse les types non mappés en schéma libre" do
      schema = SearchArgs.json_schema
      schema["properties"]["verbose"]["type"].as_s.should eq("boolean")
    end

    it "génère récursivement les schémas imbriqués" do
      schema = PersonArgs.json_schema
      address = schema["properties"]["address"]
      address["type"].as_s.should eq("object")
      address["properties"]["city"]["type"].as_s.should eq("string")
      schema["required"].as_a.map(&.as_s).should contain("address")
    end
  end

  describe "WithJsonSchema — fidélité à JSON::Serializable" do
    it "utilise la clé JSON de @[JSON::Field(key:)] et non le nom de l'ivar" do
      schema = TaggedArgs.json_schema
      schema["properties"]["userName"]["type"].as_s.should eq("string")
      schema["properties"]["userName"]["description"].as_s.should eq("Nom affiché")
      schema["properties"]["user_name"]?.should be_nil
      schema["required"].as_a.map(&.as_s).should contain("userName")
    end

    it "omet les champs ignore / ignore_deserialize (jamais lus par from_json)" do
      props = TaggedArgs.json_schema(strict: true)["properties"].as_h
      props.has_key?("cache").should be_false
      props.has_key?("computed").should be_false
    end

    it "décrit les éléments des tableaux (items), récursivement" do
      props = TaggedArgs.json_schema["properties"]
      props["tags"]["items"]["type"].as_s.should eq("string")
      props["matrix"]["items"]["type"].as_s.should eq("array")
      props["matrix"]["items"]["items"]["type"].as_s.should eq("number")
      stops = props["stops"]["items"]
      stops["type"].as_s.should eq("object")
      stops["properties"]["city"]["type"].as_s.should eq("string")
    end

    it "propage le mode strict aux objets des tableaux" do
      props = TaggedArgs.json_schema(strict: true)["properties"]
      props["stops"]["items"]["additionalProperties"].as_bool.should be_false
      props["matrix"]["type"].as_a.map(&.as_s).should eq(["array", "null"])
    end

    it "mappe un enum sur string + enum (forme de to_json)" do
      priority = TaggedArgs.json_schema["properties"]["priority"]
      priority["type"].as_s.should eq("string")
      priority["enum"].as_a.map(&.as_s).should eq(["low", "high_urgent"])
    end

    it "strict : un enum optionnel admet null dans enum (pas seulement dans type)" do
      # Revue : `type: ["string","null"]` mais `enum` sans null → null interdit.
      priority = OptionalPriorityArgs.json_schema(strict: true)["properties"]["priority"]
      priority["type"].as_a.map(&.as_s).should eq(["string", "null"])
      priority["enum"].as_a.map(&.raw).should eq(["low", "high_urgent", nil])
      # non strict : inchangé
      OptionalPriorityArgs.json_schema["properties"]["priority"]["enum"].as_a.size.should eq(2)
      # forme à omission (Anthropic) : null retiré avec l'union
      omitted = LangChain::Core::JsonSchemaStrictifier.omission_form(OptionalPriorityArgs.json_schema(strict: true))
      omitted["properties"]["priority"]["enum"].as_a.map(&.raw).should eq(["low", "high_urgent"])
      OptionalPriorityArgs.from_json(%({"priority": null})).priority.should be_nil
    end

    it "round-trip : un JSON conforme au schéma se désérialise" do
      args = TaggedArgs.from_json(%({"userName": "raj", "tags": ["a"], "stops": [{"city": "Lyon"}],
                                     "priority": "high_urgent", "matrix": [[1.5]]}))
      args.user_name.should eq("raj")
      args.priority.should eq(Priority::HighUrgent)
      args.stops.first.city.should eq("Lyon")
    end
  end

  describe "WithJsonSchema mode strict" do
    it "unionne nilables et défauts avec null, exige tous les champs" do
      schema = SearchArgs.json_schema(strict: true)

      schema["additionalProperties"].as_bool.should be_false
      required = schema["required"].as_a.map(&.as_s)
      required.should contain("query")   # déjà requis
      required.should contain("limit")   # défaut : désormais requis
      required.should contain("verbose") # nilable : désormais requis

      # nilable (Bool?) et défaut (Int32 = 5) : union null — from_json
      # accepte null dans les deux cas (nil / défaut conservé).
      schema["properties"]["verbose"]["type"].as_a.map(&.as_s).should eq(["boolean", "null"])
      schema["properties"]["limit"]["type"].as_a.map(&.as_s).should eq(["integer", "null"])
      # champ pur : pas d'union (null ferait échouer from_json)
      schema["properties"]["query"]["type"].as_s.should eq("string")
    end

    it "propage le mode strict aux objets imbriqués requis" do
      schema = PersonArgs.json_schema(strict: true)
      address = schema["properties"]["address"]
      address["type"].as_s.should eq("object") # requis : pas d'union
      address["additionalProperties"].as_bool.should be_false
      address["required"].as_a.map(&.as_s).should eq(["city"])
    end

    it "unionne un objet imbriqué nilable avec null" do
      schema = ShipmentArgs.json_schema(strict: true)
      address = schema["properties"]["address"]
      address["type"].as_a.map(&.as_s).should eq(["object", "null"])
      address["additionalProperties"].as_bool.should be_false
      schema["required"].as_a.map(&.as_s).should contain("address")

      # round-trip : l'union reflète les capacités réelles de from_json
      ShipmentArgs.from_json(%({"label": "colis", "address": null})).address.should be_nil
      ShipmentArgs.from_json(%({"label": "colis"})).address.should be_nil
    end

    it "round-trip : null accepté pour nilable/défaut, refusé pour un champ pur" do
      parsed = SearchArgs.from_json(%({"query": "x", "limit": null, "verbose": null}))
      parsed.limit.should eq(5) # null → défaut conservé
      parsed.verbose.should be_nil

      expect_raises(JSON::SerializableError) do
        SearchArgs.from_json(%({"query": null})) # champ pur : null interdit
      end
    end

    it "laisse le mode non-strict strictement inchangé (sans argument)" do
      schema = SearchArgs.json_schema
      schema["additionalProperties"]?.should be_nil
      schema["required"].as_a.map(&.as_s).should eq(["query"])
      schema["properties"]["verbose"]["type"].as_s.should eq("boolean")
    end
  end

  describe ToolChoice do
    it "expose les constructeurs ergonomiques" do
      ToolChoice.auto.kind.should eq(ToolChoice::Kind::Auto)
      ToolChoice.none.kind.should eq(ToolChoice::Kind::None)
      ToolChoice.required.kind.should eq(ToolChoice::Kind::Required)
    end

    it "force un nom pour la variante Tool" do
      choice = ToolChoice.tool("get_weather")
      choice.tool?.should be_true
      choice.tool_name.should eq("get_weather")
    end

    it "possède l'égalité structurelle" do
      ToolChoice.tool("a").should eq(ToolChoice.tool("a"))
      ToolChoice.tool("a").should_not eq(ToolChoice.tool("b"))
      ToolChoice.auto.should_not eq(ToolChoice.required)
    end

    it "rejette Tool sans nom ou avec nom vide" do
      expect_raises(ArgumentError, /exige un nom d'outil/) do
        ToolChoice.new(ToolChoice::Kind::Tool)
      end
      expect_raises(ArgumentError, /nom d'outil non vide/) do
        ToolChoice.new(ToolChoice::Kind::Tool, "")
      end
    end

    it "porte le flag disable_parallel_tool_use via les factories" do
      choice = ToolChoice.auto(disable_parallel_tool_use: true)
      choice.auto?.should be_true
      choice.disable_parallel_tool_use.should be_true

      ToolChoice.required(disable_parallel_tool_use: true).disable_parallel_tool_use.should be_true
      ToolChoice.tool("echo", disable_parallel_tool_use: true).disable_parallel_tool_use.should be_true

      # défaut : flag désactivé
      ToolChoice.required.disable_parallel_tool_use.should be_false
      ToolChoice.tool("echo").disable_parallel_tool_use.should be_false
    end

    it "distingue structuralement deux choix ne différant que par le flag" do
      ToolChoice.auto.should_not eq(ToolChoice.auto(disable_parallel_tool_use: true))
      ToolChoice.auto(disable_parallel_tool_use: true)
        .should eq(ToolChoice.auto(disable_parallel_tool_use: true))
    end

    it "rejette None + disable_parallel_tool_use (contradiction)" do
      expect_raises(ArgumentError, /contradictoire/) do
        ToolChoice.new(ToolChoice::Kind::None, disable_parallel_tool_use: true)
      end
    end
  end

  describe TypedTool do
    it "expose le schéma OpenAI complet" do
      tool = CalculatorTool.new
      schema = tool.to_openai_schema
      schema["type"].as_s.should eq("function")
      schema["function"]["name"].as_s.should eq("calculator")
      schema["function"]["description"].as_s.should eq("Additionne deux nombres.")
      schema["function"]["parameters"]["properties"]["a"]["type"].as_s.should eq("integer")
    end

    it "désérialise les arguments et exécute" do
      CalculatorTool.new.call(%({"a": 2, "b": 40})).should eq("42")
      SearchTool.new.call(%({"query": "crystal", "verbose": true}))
        .should eq("crystal (5, verbose=true)")
    end

    it "lève ToolExecutionError sur arguments invalides" do
      expect_raises(Errors::ToolExecutionError, /Arguments invalides pour l'outil 'calculator'/) do
        CalculatorTool.new.call(%({"a": "pas un int", "b": 1}))
      end
    end

    it "wrappe aussi les champs requis manquants (JSON::SerializableError)" do
      # Revue : `from_json("{}")` lève SerializableError, pas ParseException.
      expect_raises(Errors::ToolExecutionError, /Arguments invalides pour l'outil 'calculator'/) do
        CalculatorTool.new.call(%({}))
      end
    end

    it "n'impute pas au modèle une erreur JSON levée DANS execute" do
      tool = TypedLambdaTool(SearchArgs).new("api", "Appelle une API") do |_|
        JSON.parse("{réponse d'api cassée") # erreur interne à l'outil
        "jamais"
      end
      error = expect_raises(JSON::ParseException) { tool.call(%({"query": "x"})) }
      error.message.not_nil!.should_not contain("Arguments invalides")
    end

    it "supporte TypedLambdaTool via DSL" do
      tool = TypedLambdaTool(SearchArgs).new("quick_search", "Recherche rapide") do |args|
        "result: #{args.query}"
      end
      tool.name.should eq("quick_search")
      tool.call(%({"query": "crystal-lang"})).should eq("result: crystal-lang")
    end

    it "génère le schéma des TypedLambdaTool (régression macro inherited)" do
      # Le bloc `macro inherited` de TypedTool matérialise parameters_schema
      # dans chaque sous-classe concrète — sans lui, le dispatch générique
      # échoue (« no overload matches #parameters_schema »). Cette spec
      # verrouille le comportement (cf. typed_tool.cr).
      tool = TypedLambdaTool(SearchArgs).new("quick_search", "Recherche rapide") do |args|
        args.query
      end
      tool.parameters_schema["properties"]["query"]["type"].as_s.should eq("string")
      tool.to_openai_schema["function"]["parameters"]["required"]
        .as_a.map(&.as_s).should contain("query")
    end

    it "supporte LambdaTool direct" do
      tool = LambdaTool.new("raw_tool", "Outil brut") do |raw|
        "echo: #{raw}"
      end
      tool.call(%({"hello": "world"})).should eq("echo: {\"hello\": \"world\"}")
    end
  end

  describe "outils stricts" do
    it "TypedTool strict : parameters_schema en mode strict" do
      tool = SearchTool.new
      tool.strict = true
      tool.strict?.should be_true

      schema = tool.parameters_schema
      schema["additionalProperties"].as_bool.should be_false
      schema["properties"]["verbose"]["type"].as_a.map(&.as_s).should eq(["boolean", "null"])
      schema["required"].as_a.map(&.as_s).should contain("verbose")
    end

    it "TypedTool non strict : schéma et drapeau inchangés (aucun impact wire)" do
      tool = SearchTool.new
      tool.strict?.should be_false
      schema = tool.parameters_schema
      schema["additionalProperties"]?.should be_nil
      schema["properties"]["verbose"]["type"].as_s.should eq("boolean")
    end

    it "to_openai_schema n'émet function.strict que si le drapeau est posé" do
      SearchTool.new.to_openai_schema["function"].as_h["strict"]?.should be_nil

      tool = SearchTool.new
      tool.strict = true
      tool.to_openai_schema["function"].as_h["strict"].as_bool.should be_true
    end

    it "TypedLambdaTool accepte strict: en paramètre nommé" do
      tool = TypedLambdaTool(SearchArgs).new("quick_search", "Recherche", strict: true) do |args|
        args.query
      end
      tool.strict?.should be_true
      tool.parameters_schema["additionalProperties"].as_bool.should be_false
    end

    it "LambdaTool porte le drapeau (schéma brut : responsabilité de l'auteur)" do
      tool = LambdaTool.new("raw", "Outil brut", strict: true) { |raw| raw }
      tool.strict?.should be_true
    end
  end

  describe ToolRegistry do
    it "enregistre, cherche et exécute" do
      registry = ToolRegistry.new
      registry.register(CalculatorTool.new).register(SearchTool.new)

      registry.size.should eq(2)
      registry.has_tool?("calculator").should be_true
      registry["search"].should be_a(SearchTool)
      registry.execute("calculator", %({"a": 20, "b": 22})).should eq("42")
    end

    it "lève ToolNotFoundError pour un outil inconnu" do
      expect_raises(Errors::ToolNotFoundError, /Tool not found: mystere/) do
        ToolRegistry.new.execute("mystere", "{}")
      end
    end

    it "normalise les erreurs d'exécution en ToolExecutionError" do
      registry = ToolRegistry.new.register(ExplodingTool.new)
      expect_raises(Errors::ToolExecutionError, /kaboom/) do
        registry.execute("boom", "{}")
      end
    end
  end

  describe StructuredOutputRunnable do
    it "extrait un type métier en fin de chaîne LCEL" do
      prompt = PromptTemplate.from_template("{json}")
      structured = StructuredOutputRunnable(WeatherReport).new(EchoModel.new)
      chain = prompt | structured

      report = chain.invoke({"json" => %({"city": "Paris", "temperature": 20})})
      report.city.should eq("Paris")
      report.temperature.should eq(20)
    end

    it "assainit les clôtures Markdown" do
      structured = StructuredOutputRunnable(WeatherReport).new(EchoModel.new)
      value = StringPromptValue.new("```json\n{\"city\": \"Lyon\", \"temperature\": 15}\n```")
      structured.invoke(value).city.should eq("Lyon")
    end

    it "lève OutputParserError sur une réponse non conforme" do
      structured = StructuredOutputRunnable(WeatherReport).new(EchoModel.new)
      expect_raises(Errors::OutputParserError, /n'est pas un .* valide/) do
        structured.invoke(StringPromptValue.new("je ne parle pas JSON"))
      end
    end
  end

  describe "StructuredOutputRunnable natif" do
    it "délègue la contrainte à l'API et parse directement" do
      model = NativeEchoModel.new
      structured = StructuredOutputRunnable(SearchArgs).new(model, native: true)

      result = structured.invoke(StringPromptValue.new(%({"query": "crystal"})))
      result.query.should eq("crystal")

      format = model.last_format.not_nil!
      format.json_schema?.should be_true
      format.schema.not_nil!["properties"]["query"]["type"].as_s.should eq("string")
    end

    it "n'injecte PAS d'instruction système (le JSON est garanti par l'API)" do
      model = NativeScriptedModel.new([Core::AIMessage.new(%({"query": "films"}))])
      structured = StructuredOutputRunnable(SearchArgs).new(model, native: true)

      structured.invoke(StringPromptValue.new("liste les films")).query.should eq("films")
      model.calls.first.size.should eq(1) # juste le message utilisateur
    end

    it "lève NotImplementedError si le modèle ne supporte pas response_format" do
      structured = StructuredOutputRunnable(SearchArgs).new(EchoModel.new, native: true)
      expect_raises(NotImplementedError, /response_format/) do
        structured.invoke(StringPromptValue.new("{}"))
      end
    end

    it "reste assouci : le sanitizeur rattrape les clôtures Markdown résiduelles" do
      model = NativeEchoModel.new
      structured = StructuredOutputRunnable(SearchArgs).new(model, native: true)

      result = structured.invoke(StringPromptValue.new("```json\n{\"query\": \"ok\"}\n```"))
      result.query.should eq("ok")
    end
  end

  describe "StructuredOutputRunnable réparation" do
    it "répare une première réponse invalide en réinjectant l'erreur" do
      model = ScriptedChatModel.new([
        AIMessage.new("je ne parle pas JSON"),
        AIMessage.new(%({"city": "Paris", "temperature": 20})),
      ])
      structured = StructuredOutputRunnable(WeatherReport).new(model, repair_attempts: 2)

      structured.invoke(StringPromptValue.new("x")).city.should eq("Paris")

      # Le 2e appel porte la réponse fautive puis le feedback de parsing.
      second_call = model.calls[1].map(&.content)
      second_call.should contain("je ne parle pas JSON")
      second_call.join(" ").should match(/n'est pas un .*WeatherReport.* valide/)
    end

    it "repair_attempts négatif → ArgumentError (plus de boucle infinie)" do
      model = ScriptedChatModel.new([AIMessage.new("invalide")])
      expect_raises(ArgumentError, /repair_attempts/) do
        StructuredOutputRunnable(WeatherReport).new(model, repair_attempts: -1)
      end
    end

    it "repair_attempts: 0 → échec immédiat" do
      model = ScriptedChatModel.new([AIMessage.new("je ne parle pas JSON")])
      structured = StructuredOutputRunnable(WeatherReport).new(model, repair_attempts: 0)

      expect_raises(Errors::OutputParserError, /tentative/) do
        structured.invoke(StringPromptValue.new("x"))
      end
      model.calls.size.should eq(1)
    end

    it "épuise les tentatives → OutputParserError mentionnant l'épuisement" do
      model = ScriptedChatModel.new([
        AIMessage.new("invalide 1"),
        AIMessage.new("invalide 2"),
        AIMessage.new("invalide 3"),
      ])
      structured = StructuredOutputRunnable(WeatherReport).new(model, repair_attempts: 2)

      expect_raises(Errors::OutputParserError, /tentative/) do
        structured.invoke(StringPromptValue.new("x"))
      end
      model.calls.size.should eq(3)
    end

    it "mode natif : la réparation fonctionne aussi" do
      model = NativeScriptedModel.new([
        AIMessage.new("pas json"),
        AIMessage.new(%({"query": "ok"})),
      ])
      structured = StructuredOutputRunnable(SearchArgs).new(model, native: true, repair_attempts: 2)

      structured.invoke(StringPromptValue.new("liste")).query.should eq("ok")
      model.calls.size.should eq(2)
    end

    it "mode natif : la réparation ne modifie pas le prompt de l'appelant" do
      # Revue : `to_messages` exposait le tableau interne du ChatPromptValue,
      # auquel la boucle de réparation ajoutait ses messages.
      model = NativeScriptedModel.new([
        AIMessage.new("pas json"),
        AIMessage.new(%({"query": "ok"})),
      ])
      prompt = ChatPromptValue.new([HumanMessage.new("liste").as(Message)])
      StructuredOutputRunnable(SearchArgs).new(model, native: true).invoke(prompt)
      prompt.messages.size.should eq(1)
    end

    it "le message d'erreur final porte la cause" do
      # city : String reçoit 42 → l'erreur de parsing mentionne le type.
      model = ScriptedChatModel.new([AIMessage.new(%({"city": 42}))])
      structured = StructuredOutputRunnable(WeatherReport).new(model, repair_attempts: 0)

      error = expect_raises(Errors::OutputParserError, /tentative/) do
        structured.invoke(StringPromptValue.new("x"))
      end
      error.message.not_nil!.should contain("WeatherReport")
      error.message.not_nil!.should match(/was Int/)
    end
  end
end
