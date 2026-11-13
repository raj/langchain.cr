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

    def initialize(
      @model : Core::BaseChatModel,
      @tools : Core::ToolRegistry,
      @middlewares = [] of AgentMiddleware,
      @history : Memory::BaseChatHistory? = nil,
      @max_iterations : Int32 = 15,
      @tool_choice : Core::ToolChoice? = nil,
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
    # d'appel : `ToolChoice.required` force le modèle à agir, `ToolChoice.tool(n)`
    # force un outil précis au premier tour, etc. NB : `ToolChoice.none`
    # est incohérent avec un agent (boucle ReAct sans outils) — non
    # interdit, mais sans intérêt.
    def run(user_prompt : String, system_prompt : String? = nil) : Core::AIMessage
      execute(user_prompt, system_prompt, streaming: false) { |_| }
    end

    # Streaming de la boucle ReAct : événements au fil de l'eau (cf. `AgentStreamEvent`).
    #
    # Émet les deltas de texte du modèle, les appels d'outils demandés, les
    # résultats d'outils exécutés, puis l'`AIMessage` finale (`Final`). Les
    # erreurs (`ToolExecutionError`, `AgentMaxIterationsError`) se propagent
    # comme avec `run` — les événements déjà émis restent valides.
    def run_stream(user_prompt : String, system_prompt : String? = nil,
                   &on_event : AgentStreamEvent ->) : Core::AIMessage
      execute(user_prompt, system_prompt, streaming: true) { |event| on_event.call(event) }
    end

    # Implémentation partagée de `run` / `run_stream` : même sémantique,
    # seule la façon d'appeler le modèle diffère (`invoke` vs `stream` +
    # émission d'événements via `on_event`).
    private def execute(user_prompt : String, system_prompt : String?, streaming : Bool,
                        &on_event : AgentStreamEvent ->) : Core::AIMessage
      state = AgentState.new(max_iterations: @max_iterations)
      if sys = system_prompt
        state.messages << Core::SystemMessage.new(sys)
      end

      model_with_tools = @model.bind_tools(@tools.values, @tool_choice)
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

        @middlewares.each(&.before_step(state))

        # Appel LLM avec transmission de l'historique complet. En streaming,
        # `stream` yield les deltas puis retourne l'AIMessage agrégée.
        ai_message = if streaming
                       model_with_tools.stream(state.messages) do |chunk|
                         unless chunk.content.empty?
                           on_event.call(AgentStreamEvent.text_delta(chunk.content))
                         end
                       end
                     else
                       model_with_tools.invoke(state.messages)
                     end
        state.messages << ai_message

        @middlewares.each(&.after_step(state, ai_message))

        # Si l'IA n'appelle pas d'outils, la réponse finale est prête
        unless ai_message.has_tool_calls?
          if history = @history
            history.add_message(human)
            history.add_message(ai_message)
          end
          on_event.call(AgentStreamEvent.final(ai_message))
          return ai_message
        end

        # Exécution de chaque outil demandé par le modèle
        ai_message.tool_calls.not_nil!.each do |tc|
          on_event.call(AgentStreamEvent.tool_call_requested(tc))
          tool_result = @tools.execute(tc.function.name, tc.function.arguments)
          on_event.call(AgentStreamEvent.tool_result(tc, tool_result))
          tool_msg = Core::ToolMessage.new(
            tool_result,
            tool_call_id: tc.id,
            name: tc.function.name
          )
          state.messages << tool_msg
        end
      end
    end
  end
end
