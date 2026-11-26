module LangChain::Core
  # Chaîne de deux runnables composés via l'opérateur `|`.
  class Chain(Input, Middle, Output)
    include Runnable(Input, Output)

    getter first : Runnable(Input, Middle)
    getter second : Runnable(Middle, Output)

    def initialize(@first : Runnable(Input, Middle), @second : Runnable(Middle, Output))
    end

    def invoke(input : Input, config : RunnableConfig? = nil) : Output
      intermediate = run_stage(@first, input, config)
      run_stage(@second, intermediate, config)
    end

    # Exécute un stade en émettant Start/End (ou Error puis re-raise) pour
    # CHAQUE consommateur de callbacks de la config. Les chaînes imbriquées
    # produisent ainsi l'arbre de spans complet : chaque stade, modèle inclus,
    # apparaît à sa place — sans instrumenter les modèles eux-mêmes.
    #
    # Sans callbacks, AUCUN coût de traçage : les représentations
    # (`inspect`, potentiellement volumineuses — documents RAG, longues
    # conversations) ne sont calculées que si un consommateur existe.
    private def run_stage(runnable : Runnable(In, Out), input : In,
                          config : RunnableConfig?) : Out forall In, Out
      return runnable.invoke(input, config) unless traced?(config)

      emit_event(config, RunnableEvent::Kind::Start, runnable.class.name, input_repr: input.inspect)
      result = runnable.invoke(input, config)
      emit_event(config, RunnableEvent::Kind::End, runnable.class.name, output_repr: result.inspect)
      result
    rescue ex : Exception
      emit_event(config, RunnableEvent::Kind::Error, runnable.class.name, error: ex) if traced?(config)
      raise ex
    end

    private def traced?(config : RunnableConfig?) : Bool
      !!config.try { |c| !c.callbacks.empty? }
    end

    private def emit_event(config : RunnableConfig?, kind : RunnableEvent::Kind,
                           name : String, input_repr : String? = nil,
                           output_repr : String? = nil,
                           error : Exception? = nil) : Nil
      return unless config
      event = RunnableEvent.new(kind, name, config.tags, config.metadata,
        input_repr: input_repr, output_repr: output_repr, error: error)
      config.callbacks.each(&.on_event(event))
    end

    # Streaming composé — négociation d'un FAST-PATH delta, sinon repli.
    #
    # - Fast-path : si `first` produit un flux de fragments
    #   (`chunk_producer?` — modèles, ou chaîne se terminant par un modèle)
    #   et `second` en consomme (`chunk_consumer?` — parsers, ou chaîne
    #   consommant par agrégation), les tokens passent en direct à travers
    #   un canal : `(prompt | model | parser).stream` livre les deltas du
    #   modèle, parsés au fil de l'eau.
    # - Repli : chaque étape streame aussi bien qu'elle le peut (repli
    #   universel de `Runnable#stream` — une émission par étape), pour
    #   toute composition (retriever, lambda, chaîne finissant par un
    #   modèle, ...).
    def stream(input : Input, config : RunnableConfig? = nil, & : Output ->) : Nil
      if @first.chunk_producer? && @second.chunk_consumer?
        channel = @first.stream_chunks_channel(input, config)
        @second.consume_channel(channel, config) { |chunk| yield chunk }
      else
        @first.stream(input, config) do |middle|
          @second.stream(middle, config) { |chunk| yield chunk }
        end
      end
    end

    # Une chaîne produit des fragments ssi son DERNIER maillon en produit
    # (récursion : `(prompt | model)` streame dès que `model` streame).
    def chunk_producer? : Bool
      @second.chunk_producer?
    end

    # Une chaîne consomme TOUJOURS un flux — par agrégation (cf.
    # `consume_channel`) : `(model | (lambda | lambda)).stream` fonctionne.
    def chunk_consumer? : Bool
      true
    end

    # Protocole producteur — RELAIE le flux du dernier maillon (les
    # maillons amont sont invoqués une fois : un prompt n'a de toute façon
    # qu'une émission, aucune perte). Sinon, repli du contrat
    # (`super` : émission unique — sa garde macro ne se matérialise que
    # pour une sortie AIMessage, condition respectée de construction :
    # appelé seulement si `chunk_producer?`, donc chaîne aboutissant à un
    # modèle).
    def stream_chunks_channel(input : Input,
                              config : RunnableConfig? = nil) : Channel(AIMessageChunk)
      if @second.chunk_producer?
        @second.stream_chunks_channel(@first.invoke(input, config), config)
      else
        super
      end
    end

    # Protocole consommateur — agrège le flux puis streame la suite de la
    # chaîne (dégradation propre des maillons aval sans sémantique delta).
    # Le message reconstitué porte contenu, `tool_calls` ET `usage` : la
    # suite de la chaîne voit la même chose qu'avec `invoke`.
    def consume_channel(channel : Channel(AIMessageChunk),
                        config : RunnableConfig? = nil, & : Output ->) : Nil
      message = drain(channel).to_message
      @first.stream(message, config) do |middle|
        @second.stream(middle, config) { |chunk| yield chunk }
      end
    end

    # Agrège un canal de fragments en un AIMessageChunk fusionné
    # (concaténation du contenu — cf. `AIMessageChunk#+`).
    private def drain(channel : Channel(AIMessageChunk)) : AIMessageChunk
      full = channel.receive?
      return AIMessageChunk.new("") unless full
      while (chunk = channel.receive?)
        full = full + chunk
      end
      full
    end
  end
end
