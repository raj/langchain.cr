module LangChain::Agents
  # Agent autonome fondé sur le paradigme ReAct et le "Tool Calling".
  # Résout des tâches complexes en alternant raisonnement et exécution d'outils
  # jusqu'à l'obtention d'une réponse finale.
  class ToolCallingAgent
    getter model : Core::BaseChatModel
    getter tools : Core::ToolRegistry
    getter middlewares : Array(AgentMiddleware)
    getter history : Memory::BaseChatHistory?
    getter max_iterations : Int32
    getter tool_choice : Core::ToolChoice?
    getter? handle_tool_errors : Bool

    # `handle_tool_errors` (défaut `true`, comme `ToolNode` de LangChain.py) :
    # une erreur d'outil CORRIGIBLE PAR LE MODÈLE — `ToolExecutionError`
    # (arguments invalides, échec de l'outil, résultat MCP `isError`) ou
    # `ToolNotFoundError` (outil halluciné) — est renvoyée au modèle sous
    # forme de `ToolMessage` au lieu d'interrompre l'exécution : il peut
    # reformuler son appel au tour suivant. Les pannes d'infrastructure
    # (`MCPError` de transport, timeouts, erreurs d'API) se propagent
    # toujours. `false` restaure la propagation de toutes les erreurs.
    def initialize(
      @model : Core::BaseChatModel,
      @tools : Core::ToolRegistry,
      @middlewares = [] of AgentMiddleware,
      @history : Memory::BaseChatHistory? = nil,
      @max_iterations : Int32 = 15,
      @tool_choice : Core::ToolChoice? = nil,
      @handle_tool_errors : Bool = true,
    )
    end

    # Exécute la boucle ReAct pour une consigne donnée.
    #
    # Les outils sont (re)liés au modèle à CHAQUE exécution : un outil
    # enregistré dans le registre après la création de l'agent est bien
    # exposé au modèle (sinon il serait exécutable mais invisible pour lui,
    # source de `ToolNotFoundError` sur appel halluciné).
    #
    # `tool_choice` (configuré au constructeur) contrôle la politique
    # d'appel. Un choix CONTRAIGNANT — `ToolChoice.required` (le modèle doit
    # agir) ou `ToolChoice.tool(n)` (outil précis forcé) — ne s'applique
    # qu'au PREMIER tour : maintenu ensuite, il interdirait toute réponse
    # finale et la boucle finirait toujours en `AgentMaxIterationsError`.
    # Les tours suivants repassent en `auto` (le modèle décide), en
    # conservant `disable_parallel_tool_use`. `auto` et `none` s'appliquent
    # à tous les tours. NB : `ToolChoice.none` est incohérent avec un agent
    # (boucle ReAct sans outils) — non interdit, mais sans intérêt.
    #
    # `config` est transmis à chaque appel du modèle (`timeout`, callbacks)
    # et exposé aux middlewares via `AgentState#config`.
    def run(user_prompt : String, system_prompt : String? = nil,
            config : Core::RunnableConfig? = nil) : Core::AIMessage
      execute(user_prompt, system_prompt, config, streaming: false) { |_| }
    end

    # Streaming de la boucle ReAct : événements au fil de l'eau (cf. `AgentStreamEvent`).
    #
    # Émet les deltas de texte du modèle, les appels d'outils demandés, les
    # résultats d'outils exécutés, puis l'`AIMessage` finale (`Final`). Une
    # erreur d'outil renvoyée au modèle (`handle_tool_errors`) est émise
    # comme `ToolResult` avec `tool_error? == true`. Les erreurs propagées
    # (`AgentMaxIterationsError`, erreurs d'API, ...) le sont comme avec
    # `run` — les événements déjà émis restent valides.
    def run_stream(user_prompt : String, system_prompt : String? = nil,
                   config : Core::RunnableConfig? = nil,
                   &on_event : AgentStreamEvent ->) : Core::AIMessage
      execute(user_prompt, system_prompt, config, streaming: true) { |event| on_event.call(event) }
    end

    # Implémentation partagée de `run` / `run_stream` : même sémantique,
    # seule la façon d'appeler le modèle diffère (`invoke` vs `stream` +
    # émission d'événements via `on_event`).
    private def execute(user_prompt : String, system_prompt : String?,
                        config : Core::RunnableConfig?, streaming : Bool,
                        &on_event : AgentStreamEvent ->) : Core::AIMessage
      state = AgentState.new(max_iterations: @max_iterations, config: config)
      if sys = system_prompt
        state.messages << Core::SystemMessage.new(sys)
      end

      tool_list = @tools.values
      # Premier tour : choix configuré. Tours suivants : choix relâché
      # (lié paresseusement, seulement si la boucle continue).
      model_with_tools = @model.bind_tools(tool_list, @tool_choice)
      relaxed_choice = follow_up_tool_choice(@tool_choice)
      rebind_after_first_turn = relaxed_choice != @tool_choice
      human = Core::HumanMessage.new(user_prompt)

      # Mémoire : contexte des tours précédents. Le tour courant n'est
      # enregistré qu'en cas de SUCCÈS — en cas d'échec (itérations
      # épuisées, erreur d'outil), l'historique ne garde pas une question
      # orpheline sans réponse.
      if history = @history
        history.messages.each { |m| state.messages << m }
      end
      state.messages << human

      loop do
        state.iteration += 1
        if state.iteration > state.max_iterations
          raise Errors::AgentMaxIterationsError.new(
            "Nombre d'itérations maximum atteint (#{state.max_iterations})"
          )
        end

        if state.iteration == 2 && rebind_after_first_turn
          model_with_tools = @model.bind_tools(tool_list, relaxed_choice)
        end

        @middlewares.each(&.before_step(state))

        # Appel LLM avec transmission de l'historique complet. En streaming,
        # `stream` yield les deltas puis retourne l'AIMessage agrégée.
        ai_message = if streaming
                       model_with_tools.stream(state.messages, config) do |chunk|
                         unless chunk.content.empty?
                           on_event.call(AgentStreamEvent.text_delta(chunk.content))
                         end
                       end
                     else
                       model_with_tools.invoke(state.messages, config)
                     end
        state.messages << ai_message

        @middlewares.each(&.after_step(state, ai_message))

        # Si l'IA n'appelle pas d'outils, la réponse finale est prête
        unless ai_message.has_tool_calls?
          if history = @history
            # UN appel : `FileChatHistory` écrit la paire en une réécriture
            # atomique — jamais une question persistée sans sa réponse.
            history.add_messages([human, ai_message] of Core::Message)
          end
          on_event.call(AgentStreamEvent.final(ai_message))
          return ai_message
        end

        # Exécution de chaque outil demandé par le modèle
        ai_message.tool_calls.not_nil!.each do |tc|
          on_event.call(AgentStreamEvent.tool_call_requested(tc))
          tool_result, failed = run_tool(tc)
          on_event.call(AgentStreamEvent.tool_result(tc, tool_result, error: failed))
          tool_msg = Core::ToolMessage.new(
            tool_result,
            tool_call_id: tc.id,
            name: tc.function.name,
            status: failed ? Core::ToolMessage::Status::Error : Core::ToolMessage::Status::Success
          )
          state.messages << tool_msg
        end
      end
    end

    # Exécute un appel d'outil. Retourne `{résultat, échec?}` : en mode
    # `handle_tool_errors`, une erreur corrigible devient un résultat
    # textuel renvoyé au modèle (cf. `initialize`).
    private def run_tool(tool_call : Core::ToolCall) : Tuple(String, Bool)
      {@tools.execute(tool_call.function.name, tool_call.function.arguments), false}
    rescue ex : Errors::ToolExecutionError | Errors::ToolNotFoundError
      raise ex unless @handle_tool_errors
      {tool_error_message(tool_call, ex), true}
    end

    # Feedback d'erreur destiné au modèle : cause exacte + outils
    # disponibles si l'outil demandé n'existe pas.
    private def tool_error_message(tool_call : Core::ToolCall, ex : Exception) : String
      message = "Erreur lors de l'appel de l'outil '#{tool_call.function.name}' : #{ex.message}"
      if ex.is_a?(Errors::ToolNotFoundError)
        message += ". Outils disponibles : #{@tools.tools.keys.join(", ")}"
      end
      message + ". Corrigez l'appel et réessayez, ou répondez sans cet outil."
    end

    # Politique d'appel des tours suivant le premier : un choix
    # contraignant (`required`, outil forcé) est relâché en `auto`
    # (en conservant `disable_parallel_tool_use`) ; les autres sont gardés.
    private def follow_up_tool_choice(choice : Core::ToolChoice?) : Core::ToolChoice?
      return choice unless choice && (choice.required? || choice.tool?)
      choice.disable_parallel_tool_use ? Core::ToolChoice.auto(disable_parallel_tool_use: true) : nil
    end
  end
end
