module LangChain::Core
  # Contrat d'un maillon de chaîne LCEL, typé à la compilation.
  #
  # L'opérateur pipe `|` compose deux runnables lorsque la sortie du premier
  # correspond exactement à l'entrée du second (générics invariants) :
  #
  # ```
  # chain = prompt | model | parser
  # ```
  module Runnable(Input, Output)
    abstract def invoke(input : Input, config : RunnableConfig? = nil) : Output

    DEFAULT_BATCH_CONCURRENCY = 5

    # Exécution parallèle via les Fibers Crystal, à concurrence BORNÉE.
    #
    # Politique d'erreurs : toutes les entrées sont exécutées ; si au moins une
    # échoue, la première exception (par index croissant) est levée à l'issue.
    def batch(inputs : Enumerable(Input), config : RunnableConfig? = nil) : Array(Output)
      limit = config.try(&.max_concurrency) || DEFAULT_BATCH_CONCURRENCY
      permits = Channel(Nil).new(limit)
      limit.times { permits.send(nil) }

      items = inputs.to_a
      channel = Channel(Tuple(Int32, Output | Exception)).new

      items.each_with_index do |item, idx|
        permits.receive # attend un jeton : la concurrence ne dépasse jamais `limit`
        spawn do
          value : Output | Exception = begin
            invoke(item, config)
          rescue ex : Exception
            ex # propagée à l'appelant via le canal, sans tuer la fiber
          end
          # NB : libérer le jeton AVANT l'envoi du résultat. Sinon, dès que
          # items.size > limit, le main bloque sur permits.receive pendant que
          # la fiber bloque sur channel.send (canal non bufferisé) — attente
          # circulaire (deadlock constaté par la spec `borne la concurrence`).
          permits.send(nil)
          channel.send({idx, value})
        end
      end

      slots = Array(Output | Exception | Nil).new(items.size, nil)
      items.size.times do
        idx, value = channel.receive
        slots[idx] = value
      end

      slots.map do |slot|
        value = slot.not_nil!
        raise value.as(Exception) if value.is_a?(Exception)
        value.as(Output)
      end
    end

    # Surcharge de l'opérateur pipe `|`.
    def |(other : Runnable(Output, NextOutput)) forall NextOutput
      Chain(Input, Output, NextOutput).new(self, other)
    end
  end
end
