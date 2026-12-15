module LangChain::Core
  # Runnable built around a function.
  #
  # The `Proc` is positional (rather than captured as a block in `initialize`) to
  # allow the convenience constructor without a block-arity conflict —
  # the block pattern does not compile (cf. implementation.md §2.2).
  #
  # ```
  # parser = LambdaRunnable(AIMessage, String).new(&.content)
  # ```
  class LambdaRunnable(Input, Output)
    include Runnable(Input, Output)

    def initialize(@proc : Proc(Input, RunnableConfig?, Output))
    end

    # Convenience variant: ignores the config.
    def self.new(&block : Input -> Output)
      new(Proc(Input, RunnableConfig?, Output).new { |input, _config| block.call(input) })
    end

    def invoke(input : Input, config : RunnableConfig? = nil) : Output
      @proc.call(input, config)
    end
  end
end
