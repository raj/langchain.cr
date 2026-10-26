module LangChain::Core
  # Chaîne de deux runnables composés via l'opérateur `|`.
  class Chain(Input, Middle, Output)
    include Runnable(Input, Output)

    getter first : Runnable(Input, Middle)
    getter second : Runnable(Middle, Output)

    def initialize(@first : Runnable(Input, Middle), @second : Runnable(Middle, Output))
    end

    def invoke(input : Input, config : RunnableConfig? = nil) : Output
      intermediate = @first.invoke(input, config)
      @second.invoke(intermediate, config)
    end
  end
end
