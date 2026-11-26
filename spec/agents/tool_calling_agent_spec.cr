require "../spec_helper"
require "../support/scripted_chat_model"

# Middleware espion pour valider l'interception de chaque tour
class SpyMiddleware < LangChain::Agents::AgentMiddleware
  getter before_count = 0
  getter after_count = 0
  getter seen_tags = [] of Array(String)

  def before_step(state : LangChain::Agents::AgentState) : Nil
    @before_count += 1
    state.config.try { |c| @seen_tags << c.tags }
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

# Modèle scripté streemant : chaque tour = deltas de texte + (tool_calls OU réponse finale).
# `invoke` et `stream` consomment la même séquence de steps ; `stream` yield les deltas.
class ScriptedStreamAgentModel < LangChain::Core::BaseChatModel
  property steps = [] of Tuple(Array(String), Array(LangChain::Core::ToolCall)?)
  property calls = [] of Array(LangChain::Core::Message)
  @step = 0

  def invoke(input : LangChain::Core::PromptValue, config = nil) : LangChain::Core::AIMessage
    @calls << input.to_messages
    build_message
  end

  def stream(messages : Array(LangChain::Core::Message), config : LangChain::Core::RunnableConfig? = nil,
             &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    deltas, tool_calls = @steps[@step]
    deltas.each { |d| yield LangChain::Core::AIMessageChunk.new(d) unless d.empty? }
    @step += 1
    LangChain::Core::AIMessage.new(deltas.join, tool_calls: tool_calls)
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    self
  end

  private def build_message
    deltas, tool_calls = @steps[@step]
    @step += 1
    LangChain::Core::AIMessage.new(deltas.join, tool_calls: tool_calls)
  end
end

# ToolMessages de la conversation transmise au modèle (NB : `calls` référence
# le tableau d'état de l'agent — on lit la conversation finale).
def tool_messages(model : ScriptedChatModel) : Array(LangChain::Core::ToolMessage)
  model.calls.last.compact_map(&.as?(LangChain::Core::ToolMessage))
end

# Modèle streamant qui trace la config reçue par `stream`.
class RecordingStreamModel < LangChain::Core::BaseChatModel
  property received_config : LangChain::Core::RunnableConfig? = nil

  def invoke(input : LangChain::Core::PromptValue, config : LangChain::Core::RunnableConfig? = nil) : LangChain::Core::AIMessage
    LangChain::Core::AIMessage.new("ok")
  end

  def stream(messages : Array(LangChain::Core::Message), config : LangChain::Core::RunnableConfig? = nil,
             &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    @received_config = config
    LangChain::Core::AIMessage.new("ok")
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    self
  end
end

# Historique qui trace les ajouts groupés (un tableau de contenus par appel).
class BatchRecordingHistory < LangChain::Memory::InMemoryChatHistory
  getter batches = [] of Array(String)

  def add_messages(msgs : Array(LangChain::Core::Message)) : Nil
    @batches << msgs.map(&.content)
    super
  end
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

    it "persiste la paire question/réponse en UN appel (jamais de question orpheline)" do
      # Revue : deux add_message = deux réécritures FileChatHistory — un
      # échec entre les deux laissait la question sans sa réponse.
      history = BatchRecordingHistory.new
      model = ScriptedChatModel.new([Core::AIMessage.new("Bonjour !")])
      ToolCallingAgent.new(model: model, tools: Core::ToolRegistry.new, history: history).run("Salut")

      history.batches.should eq([["Salut", "Bonjour !"]])
      history.messages.map(&.content).should eq(["Salut", "Bonjour !"])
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

    describe "#run_stream" do
      it "streame la boucle complète : deltas, appel d'outil, résultat, final" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("search", "Recherche") { "42, la réponse" })

        # Tour 1 : réflexion partielle + appel d'outil ; tour 2 : réponse finale.
        model = ScriptedStreamAgentModel.new
        model.steps << {["Je cherche", "..."], [Core::ToolCall.new(id: "call_1", name: "search", arguments: "{}")]}
        model.steps << {["Voilà", " !"], nil}

        agent = ToolCallingAgent.new(model: model, tools: registry)
        events = [] of AgentStreamEvent
        returned = agent.run_stream("q") { |event| events << event }

        events.map(&.kind).should eq([
          AgentStreamEvent::Kind::TextDelta,
          AgentStreamEvent::Kind::TextDelta,
          AgentStreamEvent::Kind::ToolCallRequested,
          AgentStreamEvent::Kind::ToolResult,
          AgentStreamEvent::Kind::TextDelta,
          AgentStreamEvent::Kind::TextDelta,
          AgentStreamEvent::Kind::Final,
        ])

        # Deltas de texte dans l'ordre
        events[0].delta.should eq("Je cherche")
        events[1].delta.should eq("...")
        events[4].delta.should eq("Voilà")
        events[5].delta.should eq(" !")

        # Appel d'outil demandé (avant exécution)
        requested = events[2].tool_call.not_nil!
        requested.name.should eq("search")
        requested.id.should eq("call_1")
        events[2].tool_call_requested?.should be_true

        # Résultat d'outil
        events[3].tool_result?.should be_true
        events[3].tool_call.not_nil!.id.should eq("call_1")
        events[3].tool_result.should eq("42, la réponse")

        # Final : AIMessage complète
        final_event = events.last
        final_event.final?.should be_true
        final_event.final_message.not_nil!.content.should eq("Voilà !")

        # La valeur de retour de run_stream est l'AIMessage finale émise
        returned.content.should eq(final_event.final_message.not_nil!.content)
        returned.has_tool_calls?.should be_false
      end

      it "n'enregistre la mémoire qu'au succès (human + ai finale)" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("search", "Recherche") { "ok" })
        history = Memory::InMemoryChatHistory.new

        model = ScriptedStreamAgentModel.new
        model.steps << {["Je cherche"], [Core::ToolCall.new(id: "call_1", name: "search", arguments: "{}")]}
        model.steps << {["Voilà !"], nil}

        agent = ToolCallingAgent.new(model: model, tools: registry, history: history)
        agent.run_stream("q") { |_| }

        history.messages.size.should eq(2)
        history.messages[0].content.should eq("q")
        history.messages[1].content.should eq("Voilà !")
      end

      it "exécute les middlewares à chaque tour comme run" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("search", "Recherche") { "ok" })

        model = ScriptedStreamAgentModel.new
        model.steps << {["Je cherche"], [Core::ToolCall.new(id: "call_1", name: "search", arguments: "{}")]}
        model.steps << {["Voilà !"], nil}

        middleware = SpyMiddleware.new
        agent = ToolCallingAgent.new(
          model: model,
          tools: registry,
          middlewares: [middleware.as(AgentMiddleware)]
        )
        agent.run_stream("q") { |_| }

        middleware.before_count.should eq(2)
        middleware.after_count.should eq(2)
      end

      it "propage AgentMaxIterationsError sans émettre d'événement Final" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("loop_tool", "Outil en boucle") { "ok" })

        infinite = {[""], [Core::ToolCall.new(id: "call_inf", name: "loop_tool", arguments: "{}")]}
        model = ScriptedStreamAgentModel.new
        10.times { model.steps << infinite }

        agent = ToolCallingAgent.new(model: model, tools: registry, max_iterations: 2)

        events = [] of AgentStreamEvent
        expect_raises(Errors::AgentMaxIterationsError) do
          agent.run_stream("Boucle infinie") { |event| events << event }
        end

        events.any?(&.final?).should be_false
        # Les événements déjà émis restent valides (appels + résultats d'outils)
        events.map(&.kind).should eq([
          AgentStreamEvent::Kind::ToolCallRequested,
          AgentStreamEvent::Kind::ToolResult,
          AgentStreamEvent::Kind::ToolCallRequested,
          AgentStreamEvent::Kind::ToolResult,
        ])
      end

      it "run (non stream) reste inchangé et n'émet rien" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("search", "Recherche") { "42, la réponse" })

        model = ScriptedStreamAgentModel.new
        model.steps << {["Je cherche", "..."], [Core::ToolCall.new(id: "call_1", name: "search", arguments: "{}")]}
        model.steps << {["Voilà", " !"], nil}

        agent = ToolCallingAgent.new(model: model, tools: registry)
        answer = agent.run("q")

        answer.content.should eq("Voilà !")
        answer.has_tool_calls?.should be_false
        # invoke et stream consomment la même séquence : 2 tours au total
        model.calls.size.should eq(2)
      end
    end

    describe "erreurs d'outils (handle_tool_errors)" do
      # Revue : une ToolExecutionError interrompait tout le run — le
      # modèle ne pouvait jamais corriger un appel invalide.

      it "renvoie une erreur d'arguments au modèle, qui se corrige au tour suivant" do
        registry = Core::ToolRegistry.new
        registry.register(Core::TypedLambdaTool(WeatherArgs).new("get_weather", "Météo") do |args|
          "18°C à #{args.city}"
        end)

        bad_call = Core::AIMessage.new("", tool_calls: [
          Core::ToolCall.new(id: "c1", name: "get_weather", arguments: %({"ville": "Paris"})),
        ])
        good_call = Core::AIMessage.new("", tool_calls: [
          Core::ToolCall.new(id: "c2", name: "get_weather", arguments: %({"city": "Paris"})),
        ])
        model = ScriptedChatModel.new([bad_call, good_call, Core::AIMessage.new("18°C à Paris.")])

        result = ToolCallingAgent.new(model: model, tools: registry).run("Météo ?")

        result.content.should eq("18°C à Paris.")
        model.calls.size.should eq(3)
        error_msg, ok_msg = tool_messages(model)
        error_msg.tool_call_id.should eq("c1")
        error_msg.error?.should be_true
        ok_msg.error?.should be_false
        error_msg.content.should contain("Arguments invalides pour l'outil 'get_weather'")
        error_msg.content.should contain("Corrigez l'appel")
        ok_msg.tool_call_id.should eq("c2")
        ok_msg.content.should eq("18°C à Paris")
      end

      it "renvoie un outil halluciné au modèle avec la liste des outils disponibles" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("tool_a", "Outil A") { "a" })

        hallucinated = Core::AIMessage.new("", tool_calls: [
          Core::ToolCall.new(id: "c1", name: "inexistant", arguments: "{}"),
        ])
        model = ScriptedChatModel.new([hallucinated, Core::AIMessage.new("fin")])

        ToolCallingAgent.new(model: model, tools: registry).run("q").content.should eq("fin")
        feedback = tool_messages(model).first.content
        feedback.should contain("Tool not found: inexistant")
        feedback.should contain("Outils disponibles : tool_a")
      end

      it "normalise et renvoie une exception quelconque levée par l'outil" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("boom", "Échoue") { |_| raise "division par zéro" })

        call = Core::AIMessage.new("", tool_calls: [Core::ToolCall.new(id: "c1", name: "boom", arguments: "{}")])
        model = ScriptedChatModel.new([call, Core::AIMessage.new("désolé")])

        ToolCallingAgent.new(model: model, tools: registry).run("q").content.should eq("désolé")
        tool_messages(model).first.content.should contain("division par zéro")
      end

      it "propage l'erreur si handle_tool_errors: false (comportement historique)" do
        registry = Core::ToolRegistry.new
        registry.register(Core::TypedLambdaTool(WeatherArgs).new("get_weather", "Météo") { |args| args.city })
        call = Core::AIMessage.new("", tool_calls: [
          Core::ToolCall.new(id: "c1", name: "get_weather", arguments: %({})),
        ])
        model = ScriptedChatModel.new([call, Core::AIMessage.new("jamais atteint")])
        agent = ToolCallingAgent.new(model: model, tools: registry, handle_tool_errors: false)

        expect_raises(Errors::ToolExecutionError, /Arguments invalides/) { agent.run("q") }
        model.calls.size.should eq(1)
      end

      it "propage toujours les pannes d'infrastructure (MCPError de transport)" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("remote", "Outil MCP") do |_|
          raise Errors::MCPError.new("Connexion MCP fermée inopinément")
        end)
        call = Core::AIMessage.new("", tool_calls: [Core::ToolCall.new(id: "c1", name: "remote", arguments: "{}")])
        model = ScriptedChatModel.new([call, Core::AIMessage.new("jamais atteint")])

        expect_raises(Errors::MCPError, /Connexion MCP fermée/) do
          ToolCallingAgent.new(model: model, tools: registry).run("q")
        end
      end

      it "run_stream signale l'échec via ToolResult#tool_error?" do
        registry = Core::ToolRegistry.new
        registry.register(Core::TypedLambdaTool(WeatherArgs).new("get_weather", "Météo") { |args| args.city })

        model = ScriptedStreamAgentModel.new
        model.steps << {[""], [Core::ToolCall.new(id: "c1", name: "get_weather", arguments: %({}))]}
        model.steps << {["ok"], nil}

        events = [] of AgentStreamEvent
        ToolCallingAgent.new(model: model, tools: registry).run_stream("q") { |e| events << e }

        result_event = events.find!(&.tool_result?)
        result_event.tool_error?.should be_true
        result_event.tool_result.not_nil!.should contain("Arguments invalides")
        events.last.final?.should be_true
      end
    end

    describe "tool_choice contraignant limité au premier tour" do
      # Revue : un choix `required` / outil forcé maintenu à chaque tour
      # interdisait toute réponse finale → AgentMaxIterationsError garantie.

      it "ToolChoice.required : forcé au 1er tour, relâché ensuite — l'agent conclut" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("tool_a", "Outil A") { "a" })
        call = Core::AIMessage.new("", tool_calls: [Core::ToolCall.new(id: "c1", name: "tool_a", arguments: "{}")])
        model = ScriptedChatModel.new([call, Core::AIMessage.new("réponse finale")])

        agent = ToolCallingAgent.new(model: model, tools: registry,
          tool_choice: Core::ToolChoice.required, max_iterations: 3)

        agent.run("q").content.should eq("réponse finale")
        model.call_tool_choices.should eq([Core::ToolChoice.required, nil])
      end

      it "ToolChoice.tool(n) avec disable_parallel_tool_use : relâché en auto en conservant le flag" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("tool_a", "Outil A") { "a" })
        call = Core::AIMessage.new("", tool_calls: [Core::ToolCall.new(id: "c1", name: "tool_a", arguments: "{}")])
        model = ScriptedChatModel.new([call, call, Core::AIMessage.new("fin")])

        forced = Core::ToolChoice.tool("tool_a", disable_parallel_tool_use: true)
        ToolCallingAgent.new(model: model, tools: registry, tool_choice: forced).run("q")

        relaxed = Core::ToolChoice.auto(disable_parallel_tool_use: true)
        model.call_tool_choices.should eq([forced, relaxed, relaxed])
      end

      it "ToolChoice.auto est conservé à tous les tours" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("tool_a", "Outil A") { "a" })
        call = Core::AIMessage.new("", tool_calls: [Core::ToolCall.new(id: "c1", name: "tool_a", arguments: "{}")])
        model = ScriptedChatModel.new([call, Core::AIMessage.new("fin")])

        choice = Core::ToolChoice.auto(disable_parallel_tool_use: true)
        ToolCallingAgent.new(model: model, tools: registry, tool_choice: choice).run("q")

        model.call_tool_choices.should eq([choice, choice])
      end
    end
  end

  describe "propagation de RunnableConfig" do
    it "AgentExecutor#invoke transmet la config au modèle et aux middlewares" do
      # Revue : la config LCEL (timeout, tags...) était ignorée par l'exécuteur.
      registry = Core::ToolRegistry.new
      registry.register(Core::LambdaTool.new("tool_a", "Outil A") { "a" })
      call = Core::AIMessage.new("", tool_calls: [Core::ToolCall.new(id: "c1", name: "tool_a", arguments: "{}")])
      model = ScriptedChatModel.new([call, Core::AIMessage.new("fin")])
      spy = SpyMiddleware.new
      agent = ToolCallingAgent.new(model: model, tools: registry, middlewares: [spy.as(AgentMiddleware)])

      config = Core::RunnableConfig.new(tags: ["prod"], timeout: 5.seconds)
      AgentExecutor.new(agent).invoke("q", config).content.should eq("fin")

      model.call_configs.should eq([config, config])
      spy.seen_tags.should eq([["prod"], ["prod"]])
    end

    it "run_stream transmet la config au streaming du modèle" do
      model = RecordingStreamModel.new
      config = Core::RunnableConfig.new(timeout: 3.seconds)
      ToolCallingAgent.new(model: model, tools: Core::ToolRegistry.new).run_stream("q", config: config) { |_| }
      model.received_config.should eq(config)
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

    it "run_stream délègue à ToolCallingAgent#run_stream" do
      registry = Core::ToolRegistry.new

      model = ScriptedStreamAgentModel.new
      model.steps << {["Réponse ", "finale"], nil}

      agent = ToolCallingAgent.new(model: model, tools: registry)
      executor = AgentExecutor.new(agent, system_prompt: "Système")

      events = [] of AgentStreamEvent
      result = executor.run_stream("Question") { |event| events << event }

      result.content.should eq("Réponse finale")
      events.map(&.kind).should eq([
        AgentStreamEvent::Kind::TextDelta,
        AgentStreamEvent::Kind::TextDelta,
        AgentStreamEvent::Kind::Final,
      ])
      events.last.final_message.not_nil!.content.should eq("Réponse finale")
    end
  end
end
