module LangChain::Agents
  # État d'exécution d'un agent au cours de sa boucle de raisonnement (ReAct).
  class AgentState
    property messages : Array(Core::Message)
    property iteration : Int32
    property max_iterations : Int32
    property extra : Hash(String, JSON::Any)
    # Configuration d'exécution du run (`tags`, `metadata`, `timeout`...) —
    # accessible aux middlewares pour le traçage.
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
