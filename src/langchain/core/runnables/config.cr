module LangChain::Core
  # Runtime configuration propagated along an LCEL chain.
  #
  # - `max_concurrency`: applied by `Runnable#batch` (fiber bound).
  # - `timeout`: maximum socket read/write delay PER REQUEST, passed
  #   to providers via `invoke(input, config)` and applied by `ClientPool`
  #   (exceeding it raises `Errors::TimeoutError`).
  # - `tags` / `metadata`: joined to callback events, and exposed
  #   to agent middlewares via `AgentState#config` (tracing).
  # - `callbacks`: lifecycle callback handlers, consumed
  #   by composed chains (`Chain#invoke`).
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
