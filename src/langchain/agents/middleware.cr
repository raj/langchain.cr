module LangChain::Agents
  # Système d'interception d'un agent pour le traçage, les gardes, les métriques
  # ou les limitations de sécurité.
  abstract class AgentMiddleware
    # Invoqué avant chaque appel au modèle de langage.
    def before_step(state : AgentState) : Nil
    end

    # Invoqué après la réponse du modèle de langage pour l'étape courante.
    def after_step(state : AgentState, step_message : Core::Message) : Nil
    end
  end
end
