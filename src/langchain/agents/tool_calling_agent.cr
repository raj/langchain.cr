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

        # Appel LLM avec transmission de l'historique complet
        ai_message = model_with_tools.invoke(state.messages)
        state.messages << ai_message

        @middlewares.each(&.after_step(state, ai_message))

        # Si l'IA n'appelle pas d'outils, la réponse finale est prête
        unless ai_message.has_tool_calls?
          if history = @history
            history.add_message(human)
            history.add_message(ai_message)
          end
          return ai_message
        end

        # Exécution de chaque outil demandé par le modèle
        ai_message.tool_calls.not_nil!.each do |tc|
          tool_result = @tools.execute(tc.function.name, tc.function.arguments)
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
