require "../spec_helper"
require "../support/scripted_chat_model"

# Middleware espion pour valider l'interception de chaque tour
class SpyMiddleware < LangChain::Agents::AgentMiddleware
  getter before_count = 0
  getter after_count = 0

  def before_step(state : LangChain::Agents::AgentState) : Nil
    @before_count += 1
  end

  def after_step(state : LangChain::Agents::AgentState, step_message : LangChain::Core::Message) : Nil
    @after_count += 1
  end
end

struct LocationArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema
  getter user : String
end

struct WeatherArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema
  getter city : String
end

module LangChain::Agents
  describe ToolCallingAgent do
    it "résout un problème multi-étapes impliquant 2 outils successifs sans intervention humaine" do
      # Définition des outils
      registry = Core::ToolRegistry.new
      registry.register(Core::TypedLambdaTool(LocationArgs).new("get_user_location", "Localise l'utilisateur") do |args|
        args.user == "alice" ? "Paris" : "Inconnu"
      end)
      registry.register(Core::TypedLambdaTool(WeatherArgs).new("get_weather", "Météo pour une ville") do |args|
        "18°C ensoleillé à #{args.city}"
      end)

      # Préparation du modèle scripté :
      # Tour 1: Appel de get_user_location
      # Tour 2: Appel de get_weather avec la ville obtenue
      # Tour 3: Réponse finale
      step1 = Core::AIMessage.new(
        "",
        tool_calls: [Core::ToolCall.new(
          id: "call_loc_1",
          name: "get_user_location",
          arguments: %({"user": "alice"})
        )]
      )

      step2 = Core::AIMessage.new(
        "",
        tool_calls: [Core::ToolCall.new(
          id: "call_weather_1",
          name: "get_weather",
          arguments: %({"city": "Paris"})
        )]
      )

      step3 = Core::AIMessage.new("Il fait 18°C ensoleillé à Paris chez Alice.")

      model = ScriptedChatModel.new([step1, step2, step3])
      middleware = SpyMiddleware.new

      agent = ToolCallingAgent.new(
        model: model,
        tools: registry,
        middlewares: [middleware.as(AgentMiddleware)],
        max_iterations: 5
      )

      final_answer = agent.run("Quel temps fait-il chez Alice ?", system_prompt: "Tu es utile.")

      final_answer.content.should eq("Il fait 18°C ensoleillé à Paris chez Alice.")
      middleware.before_count.should eq(3)
      middleware.after_count.should eq(3)
    end

    it "arrête l'exécution et lève AgentMaxIterationsError si max_iterations est dépassé" do
      registry = Core::ToolRegistry.new
      registry.register(Core::LambdaTool.new("loop_tool", "Outil en boucle") { "ok" })

      # Modèle qui génère indéfiniment un tool call
      infinite_tool_call = -> {
        Core::AIMessage.new(
          "",
          tool_calls: [Core::ToolCall.new(
            id: "call_inf",
            name: "loop_tool",
            arguments: "{}"
          )]
        )
      }

      responses = (1..10).map { infinite_tool_call.call }
      model = ScriptedChatModel.new(responses)

      agent = ToolCallingAgent.new(
        model: model,
        tools: registry,
        max_iterations: 3
      )

      expect_raises(Errors::AgentMaxIterationsError, /Nombre d'itérations maximum atteint \(3\)/) do
        agent.run("Boucle infinie")
      end
    end

    it "restitue le contexte d'un tour précédent lorsqu'une mémoire est configurée" do
      registry = Core::ToolRegistry.new
      history = Memory::InMemoryChatHistory.new

      # Tour 1
      model1 = ScriptedChatModel.new([Core::AIMessage.new("Enchanté Bob !")])
      agent1 = ToolCallingAgent.new(model: model1, tools: registry, history: history)
      agent1.run("Je m'appelle Bob")

      history.messages.size.should eq(2)
      history.messages[0].content.should eq("Je m'appelle Bob")
      history.messages[1].content.should eq("Enchanté Bob !")

      # Tour 2
      model2 = ScriptedChatModel.new([Core::AIMessage.new("Tu t'appelles Bob.")])
      agent2 = ToolCallingAgent.new(model: model2, tools: registry, history: history)
      agent2.run("Quel est mon prénom ?")

      # Vérifie que le prompt du tour 2 incluait bien les messages du tour 1
      last_call_messages = model2.calls.first
      last_call_messages.map(&.content).should contain("Je m'appelle Bob")
      last_call_messages.map(&.content).should contain("Enchanté Bob !")
      last_call_messages.map(&.content).should contain("Quel est mon prénom ?")
    end

    it "expose au modèle un outil enregistré APRÈS la création de l'agent" do
      registry = Core::ToolRegistry.new
      model = ScriptedChatModel.new([Core::AIMessage.new("ok")])

      agent = ToolCallingAgent.new(model: model, tools: registry)
      # Enregistrement tardif : le re-binding par run doit l'exposer au modèle.
      registry.register(Core::LambdaTool.new("late_tool", "Enregistré tardivement") { "ok" })

      agent.run("question")
      model.bound_tools_list.map(&.name).should contain("late_tool")
    end

    it "transmet son tool_choice au modèle lié (forçage d'un outil précis)" do
      registry = Core::ToolRegistry.new
      registry.register(Core::LambdaTool.new("tool_a", "Outil A") { "a" })
      registry.register(Core::LambdaTool.new("tool_b", "Outil B") { "b" })

      model = ScriptedChatModel.new([Core::AIMessage.new("ok")])
      agent = ToolCallingAgent.new(
        model: model,
        tools: registry,
        tool_choice: Core::ToolChoice.tool("tool_b")
      )

      agent.run("question")
      model.bound_tool_choice.should eq(Core::ToolChoice.tool("tool_b"))
    end

    it "n'enregistre pas le tour dans la mémoire si l'agent échoue" do
      registry = Core::ToolRegistry.new
      registry.register(Core::LambdaTool.new("loop_tool", "Outil en boucle") { "ok" })
      history = Memory::InMemoryChatHistory.new

      infinite_tool_call = -> {
        Core::AIMessage.new(
          "",
          tool_calls: [Core::ToolCall.new(
            id: "call_inf",
            name: "loop_tool",
            arguments: "{}"
          )]
        )
      }
      model = ScriptedChatModel.new((1..10).map { infinite_tool_call.call })

      agent = ToolCallingAgent.new(
        model: model,
        tools: registry,
        history: history,
        max_iterations: 3
      )

      expect_raises(Errors::AgentMaxIterationsError) do
        agent.run("Boucle infinie")
      end

      # Pas de question orpheline sans réponse dans l'historique.
      history.messages.should be_empty
    end
  end

  describe AgentExecutor do
    it "s'exécute comme un Runnable LCEL" do
      registry = Core::ToolRegistry.new
      model = ScriptedChatModel.new([Core::AIMessage.new("Réponse finale de l'exécuteur")])
      agent = ToolCallingAgent.new(model: model, tools: registry)
      executor = AgentExecutor.new(agent, system_prompt: "Système")

      # Invocable comme un Runnable(String, AIMessage)
      result = executor.invoke("Question")
      result.content.should eq("Réponse finale de l'exécuteur")
    end
  end
end
