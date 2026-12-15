module LangChain::Agents
  # Execution state of an agent during its reasoning loop (ReAct).
  class AgentState
    property messages : Array(Core::Message)
    property iteration : Int32
    property max_iterations : Int32
    property extra : Hash(String, JSON::Any)
    # Run configuration (`tags`, `metadata`, `timeout`...) —
    # accessible to middlewares for tracing.
    property config : Core::RunnableConfig?

    def initialize(
      @messages : Array(Core::Message) = [] of Core::Message,
      @max_iterations : Int32 = 15,
      @config : Core::RunnableConfig? = nil,
    )
      @iteration = 0
      @extra = Hash(String, JSON::Any).new
    end
  end
end
