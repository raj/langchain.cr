module LangChain::Agents
  # Exécuteur d'agent composable en LCEL (`Runnable(String, AIMessage)`).
  # Encapsule la boucle d'exécution d'un `ToolCallingAgent`.
  class AgentExecutor
    include Core::Runnable(String, Core::AIMessage)

    getter agent : ToolCallingAgent
    getter system_prompt : String?

    def initialize(@agent : ToolCallingAgent, @system_prompt : String? = nil)
    end

    # Contrat LCEL : `config` (timeout, tags, metadata...) est propagé à
    # l'agent — modèle et middlewares.
    def invoke(input : String, config : Core::RunnableConfig? = nil) : Core::AIMessage
      @agent.run(input, system_prompt: @system_prompt, config: config)
    end

    def run(input : String, system_prompt : String? = nil,
            config : Core::RunnableConfig? = nil) : Core::AIMessage
      @agent.run(input, system_prompt: system_prompt || @system_prompt, config: config)
    end

    # Streaming de l'agent via l'exécuteur (délègue à ToolCallingAgent#run_stream).
    # NB : `Runnable#stream` (contrat LCEL) reste le repli dégradé à émission
    # unique — les événements d'agent ne sont pas des AIMessage.
    def run_stream(input : String, system_prompt : String? = nil,
                   config : Core::RunnableConfig? = nil,
                   &on_event : AgentStreamEvent ->) : Core::AIMessage
      @agent.run_stream(input, system_prompt: system_prompt || @system_prompt,
        config: config) { |event| on_event.call(event) }
    end
  end
end
