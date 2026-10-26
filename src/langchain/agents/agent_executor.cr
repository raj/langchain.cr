module LangChain::Agents
  # Exécuteur d'agent composable en LCEL (`Runnable(String, AIMessage)`).
  # Encapsule la boucle d'exécution d'un `ToolCallingAgent`.
  class AgentExecutor
    include Core::Runnable(String, Core::AIMessage)

    getter agent : ToolCallingAgent
    getter system_prompt : String?

    def initialize(@agent : ToolCallingAgent, @system_prompt : String? = nil)
    end

    def invoke(input : String, config : Core::RunnableConfig? = nil) : Core::AIMessage
      @agent.run(input, system_prompt: @system_prompt)
    end

    def run(input : String, system_prompt : String? = nil) : Core::AIMessage
      @agent.run(input, system_prompt: system_prompt || @system_prompt)
    end
  end
end
