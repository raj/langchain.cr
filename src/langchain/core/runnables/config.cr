module LangChain::Core
  # Configuration d'exécution propagée le long d'une chaîne LCEL.
  #
  # - `max_concurrency` : appliqué par `Runnable#batch` (borne de fibers).
  # - `timeout` : délai max de lecture/écriture socket PAR REQUÊTE, transmis
  #   aux providers via `invoke(input, config)` et appliqué par `ClientPool`
  #   (un dépassement lève `Errors::TimeoutError`).
  # - `tags` / `metadata` : joints aux événements de callbacks, et exposés
  #   aux middlewares d'agent via `AgentState#config` (traçage).
  # - `callbacks` : gestionnaires de callbacks du cycle de vie, consommés
  #   par les chaînes composées (`Chain#invoke`).
  struct RunnableConfig
    getter tags : Array(String)
    getter metadata : Hash(String, String)
    getter max_concurrency : Int32?
    getter timeout : Time::Span?
    getter callbacks : Array(CallbackHandler)

    def initialize(
      @tags : Array(String) = [] of String,
      @metadata : Hash(String, String) = {} of String => String,
      @max_concurrency : Int32? = nil,
      @timeout : Time::Span? = nil,
      @callbacks : Array(CallbackHandler) = [] of CallbackHandler,
    )
    end
  end
end
