module LangChain::Agents
  # Composable agent executor in LCEL (`Runnable(String, AIMessage)`).
  # Encapsulates the execution loop of a `ToolCallingAgent`.
  class AgentExecutor
    include Core::Runnable(String, Core::AIMessage)

    getter agent : ToolCallingAgent
    getter system_prompt : String?

    def initialize(@agent : ToolCallingAgent, @system_prompt : String? = nil)
    end

    # LCEL contract: `config` (timeout, tags, metadata...) is propagated to
    # the agent — model and middlewares.
    def invoke(input : String, config : Core::RunnableConfig? = nil) : Core::AIMessage
      @agent.run(input, system_prompt: @system_prompt, config: config)
    end

    def run(input : String, system_prompt : String? = nil,
            config : Core::RunnableConfig? = nil) : Core::AIMessage
      @agent.run(input, system_prompt: system_prompt || @system_prompt, config: config)
    end

    # Streaming of the agent via the executor (delegates to ToolCallingAgent#run_stream).
    # NB: `Runnable#stream` (LCEL contract) remains the degraded fallback with a single
    # emission — agent events are not AIMessages.
    def run_stream(input : String, system_prompt : String? = nil,
                   config : Core::RunnableConfig? = nil,
                   &on_event : AgentStreamEvent ->) : Core::AIMessage
      @agent.run_stream(input, system_prompt: system_prompt || @system_prompt,
        config: config) { |event| on_event.call(event) }
    end
  end
end
