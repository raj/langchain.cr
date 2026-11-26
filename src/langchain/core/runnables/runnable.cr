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

    # Streaming LCEL : émet 0..n fragments DE TYPE Output (bloc) — les
    # consommateurs doivent agréger eux-mêmes si nécessaire.
    #
    # Repli universel — une émission unique avec le résultat complet :
    # toute étape sans sémantique delta (prompts, lambdas, structured
    # output...) se dégrade proprement, jamais d'échec.
    #
    # ## Protocole delta (fragments `AIMessageChunk`)
    # Seuls les MODÈLES produisent des deltas (≠ leur sortie `AIMessage`).
    # La composition passe par trois méthodes à défauts cohérents —
    # NB : `responds_to?` ne rétrécit pas un type module, d'où des
    # prédicats à dispatch virtuel :
    # - `chunk_producer?` — l'étape peut produire un flux de fragments
    #   (modèles ; chaînes se terminant par un producteur, par récursion) ;
    # - `chunk_consumer?` — l'étape peut consommer un flux de fragments
    #   (parsers ; toute chaîne, par agrégation) ;
    # - `stream_chunks_channel` / `consume_channel` — le flux lui-même.
    # N'appeler ces deux dernières QUE si le prédicat correspondant est
    # vrai (les corps à garde macro ne se matérialisent que pour les
    # instantiations productrices).
    #
    # ## Puits explicites (`stream_into` / `consume_into`)
    # `stream` et `consume_channel` sont l'API publique, définies UNE fois
    # ici : elles capturent le bloc et délèguent aux points d'extension
    # `stream_into` / `consume_into`, qui reçoivent le bloc comme `Proc`
    # ORDINAIRE (« puits »). Les implémentations surchargent ces derniers.
    #
    # Pourquoi : une `Chain` peut contenir une chaîne de même signature.
    # Avec des blocs à `yield` — toujours inlinés — une chaîne homogène
    # (`lambda(String, String) | lambda(String, String)`) ne compilait pas
    # (« recursive block expansion »). Un `Proc` passé en argument n'est
    # pas inliné : la récursion se résout comme un appel ordinaire.
    #
    # Conséquence : le bloc de `stream` LCEL est capturé — `break` y est
    # interdit (utilisez `next`, ou une exception pour interrompre).
    # `BaseChatModel#stream(messages)` (hors LCEL) garde le `yield`.
    def stream(input : Input, config : RunnableConfig? = nil, &block : Output ->) : Nil
      stream_into(input, config, block)
    end

    # Point d'extension de `stream` — défaut : UNE émission (`invoke`).
    def stream_into(input : Input, config : RunnableConfig?, sink : Proc(Output, Nil)) : Nil
      sink.call(invoke(input, config))
    end

    # L'étape produit-elle un flux de fragments `AIMessageChunk` ?
    def chunk_producer? : Bool
      false
    end

    # L'étape peut-elle consommer un flux de fragments `AIMessageChunk` ?
    def chunk_consumer? : Bool
      false
    end

    # Protocole producteur — appelé seulement si `chunk_producer?`.
    # Défaut : canal à une émission unique (vue `AIMessageChunk` du
    # résultat complet). La garde macro ne matérialise ce corps QUE pour
    # une sortie `AIMessage` — condition nécessaire pour fragmenter.
    # Un échec d'`invoke` est transmis au consommateur (`ChunkChannel#fail`)
    # au lieu de tuer la fiber.
    def stream_chunks_channel(input : Input,
                              config : RunnableConfig? = nil) : Channel(AIMessageChunk)
      {% if Output == AIMessage %}
        channel = ChunkChannel.new(1)
        spawn do
          begin
            result = invoke(input, config)
            channel.send(AIMessageChunk.new(result.content))
            channel.close
          rescue Channel::ClosedError
            # consommateur parti : rien à transmettre
          rescue ex
            channel.fail(ex)
          end
        end
        channel
      {% else %}
        raise NotImplementedError.new(
          "cette étape ne produit pas d'AIMessage — pas de fragments à relayer")
      {% end %}
    end

    # Protocole consommateur — appelé seulement si `chunk_consumer?`.
    def consume_channel(channel : Channel(AIMessageChunk),
                        config : RunnableConfig? = nil, &block : Output ->) : Nil
      consume_into(channel, config, block)
    end

    # Point d'extension de `consume_channel`. Défaut : incohérence de
    # protocole (les consommateurs réels — parsers, chaînes — surchargent).
    def consume_into(channel : Channel(AIMessageChunk), config : RunnableConfig?,
                     sink : Proc(Output, Nil)) : Nil
      raise NotImplementedError.new(
        "#{self.class} ne consomme pas de flux de fragments (chunk_consumer? == false)")
    end

    # Exécution parallèle via les Fibers Crystal, à concurrence BORNÉE.
    #
    # Politique d'erreurs : toutes les entrées sont exécutées ; si au moins une
    # échoue, la première exception (par index croissant) est levée à l'issue.
    def batch(inputs : Enumerable(Input), config : RunnableConfig? = nil) : Array(Output)
      limit = config.try(&.max_concurrency) || DEFAULT_BATCH_CONCURRENCY
      # Une borne < 1 n'accorderait aucun jeton : deadlock garanti.
      if limit < 1
        raise ArgumentError.new("max_concurrency doit être au moins égal à 1 (reçu : #{limit})")
      end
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

      # Résultat enveloppé dans un Tuple : `nil` marque une case non
      # remplie SANS se confondre avec un résultat `nil` légitime (sortie
      # nilable).
      slots = Array(Tuple(Output | Exception)?).new(items.size, nil)
      items.size.times do
        idx, value = channel.receive
        slots[idx] = {value}
      end

      slots.map do |slot|
        value = slot.not_nil![0]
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
