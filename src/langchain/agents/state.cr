module LangChain::Agents
  # État d'exécution d'un agent au cours de sa boucle de raisonnement (ReAct).
  class AgentState
    property messages : Array(Core::Message)
    property iteration : Int32
    property max_iterations : Int32
    property extra : Hash(String, JSON::Any)

    def initialize(
      @messages : Array(Core::Message) = [] of Core::Message,
      @max_iterations : Int32 = 15,
    )
      @iteration = 0
      @extra = Hash(String, JSON::Any).new
    end
  end
end
