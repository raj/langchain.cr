module LangChain::Agents
  # Agent interception system for tracing, guards, metrics
  # or security limits.
  abstract class AgentMiddleware
    # Invoked before each call to the language model.
    def before_step(state : AgentState) : Nil
    end

    # Invoked after the language model's response for the current step.
    def after_step(state : AgentState, step_message : Core::Message) : Nil
    end
  end
end
