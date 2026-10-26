module LangChain::Core
  # Runnable construit autour d'une fonction.
  #
  # Le `Proc` est positionnel (et non capturé en bloc dans `initialize`) pour
  # permettre le constructeur de convenance sans conflit d'arité de bloc —
  # le pattern à bloc ne compile pas (cf. implementation.md §2.2).
  #
  # ```
  # parser = LambdaRunnable(AIMessage, String).new(&.content)
  # ```
  class LambdaRunnable(Input, Output)
    include Runnable(Input, Output)

    def initialize(@proc : Proc(Input, RunnableConfig?, Output))
    end

    # Variante ergonomique : ignore la config.
    def self.new(&block : Input -> Output)
      new(Proc(Input, RunnableConfig?, Output).new { |input, _config| block.call(input) })
    end

    def invoke(input : Input, config : RunnableConfig? = nil) : Output
      @proc.call(input, config)
    end
  end
end
