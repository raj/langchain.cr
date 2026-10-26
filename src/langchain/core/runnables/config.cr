module LangChain::Core
  # Configuration d'exécution propagée le long d'une chaîne LCEL.
  #
  # - `max_concurrency` : appliqué par `Runnable#batch` (borne de fibers).
  # - `timeout` : appliqué par les providers (select autour de l'appel réseau).
  # - `tags` / `metadata` : consommés par les middlewares d'agent (traçage).
  struct RunnableConfig
    getter tags : Array(String)
    getter metadata : Hash(String, String)
    getter max_concurrency : Int32?
    getter timeout : Time::Span?

    def initialize(
      @tags : Array(String) = [] of String,
      @metadata : Hash(String, String) = {} of String => String,
      @max_concurrency : Int32? = nil,
      @timeout : Time::Span? = nil,
    )
    end
  end
end
