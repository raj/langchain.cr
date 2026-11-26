module LangChain::Core
  # Chaîne de deux runnables composés via l'opérateur `|`.
  #
  # ## Maillons capturés en closures (contournement compilateur)
  # La chaîne ne garde PAS ses maillons dans des ivars typées par le module
  # (`@first : Runnable(Input, Middle)`) : Crystal 1.18 fige le type virtuel
  # d'une telle ivar sur les implémentations connues au premier typage. Dès
  # qu'une hiérarchie de classes (parsers, modèles) inclut
  # `Runnable(I, O)`, une classe générique instanciée ensuite (une
  # `LambdaRunnable(I, O)`, une autre `Chain`) est dispatchée comme un
  # membre de cette hiérarchie : mauvais résultat, voire segfault. Exemple
  # vérifié : `model | StringOutputParser` puis `model | lambda(AIMessage,
  # String)` — le second `invoke` renvoyait le résultat du parser.
  #
  # `initialize` est instancié avec les types CONCRETS des maillons : les
  # opérations y sont capturées dans des `Proc` typés, sans dispatch virtuel
  # ultérieur. Le streaming passe par des puits `Proc` (cf.
  # `Runnable#stream`) : une chaîne homogène (`lambda(String, String) |
  # lambda(String, String)`) se streame sans récursion d'inlining.
  class Chain(Input, Middle, Output)
    include Runnable(Input, Output)

    # Noms des classes des maillons (événements de traçage).
    getter first_name : String
    getter second_name : String

    @first_invoke : Proc(Input, RunnableConfig?, Middle)
    @second_invoke : Proc(Middle, RunnableConfig?, Output)
    @first_stream : Proc(Input, RunnableConfig?, Proc(Middle, Nil), Nil)
    @second_stream : Proc(Middle, RunnableConfig?, Proc(Output, Nil), Nil)
    @first_chunks : Proc(Input, RunnableConfig?, Channel(AIMessageChunk))
    @second_chunks : Proc(Middle, RunnableConfig?, Channel(AIMessageChunk))
    @second_consume : Proc(Channel(AIMessageChunk), RunnableConfig?, Proc(Output, Nil), Nil)
    @first_producer : Bool
    @second_producer : Bool
    @second_consumer : Bool

    def initialize(first : Runnable(Input, Middle), second : Runnable(Middle, Output))
      @first_name = first.class.name
      @second_name = second.class.name
      @first_producer = first.chunk_producer?
      @second_producer = second.chunk_producer?
      @second_consumer = second.chunk_consumer?

      # `.as` : un maillon peut retourner un sous-type (covariance, ex.
      # `PromptTemplate#invoke` → `StringPromptValue` pour `PromptValue`).
      @first_invoke = Proc(Input, RunnableConfig?, Middle).new do |input, config|
        first.invoke(input, config).as(Middle)
      end
      @second_invoke = Proc(Middle, RunnableConfig?, Output).new do |input, config|
        second.invoke(input, config).as(Output)
      end
      @first_stream = Proc(Input, RunnableConfig?, Proc(Middle, Nil), Nil).new do |input, config, sink|
        first.stream_into(input, config, sink)
        nil
      end
      @second_stream = Proc(Middle, RunnableConfig?, Proc(Output, Nil), Nil).new do |input, config, sink|
        second.stream_into(input, config, sink)
        nil
      end
      @first_chunks = Proc(Input, RunnableConfig?, Channel(AIMessageChunk)).new do |input, config|
        first.stream_chunks_channel(input, config)
      end
      @second_chunks = Proc(Middle, RunnableConfig?, Channel(AIMessageChunk)).new do |input, config|
        second.stream_chunks_channel(input, config)
      end
      @second_consume = Proc(Channel(AIMessageChunk), RunnableConfig?, Proc(Output, Nil), Nil).new do |channel, config, sink|
        second.consume_into(channel, config, sink)
        nil
      end
    end

    def invoke(input : Input, config : RunnableConfig? = nil) : Output
      intermediate = run_stage(@first_name, input, config, @first_invoke)
      run_stage(@second_name, intermediate, config, @second_invoke)
    end

    # Exécute un stade en émettant Start/End (ou Error puis re-raise) pour
    # CHAQUE consommateur de callbacks de la config. Les chaînes imbriquées
    # produisent ainsi l'arbre de spans complet : chaque stade, modèle inclus,
    # apparaît à sa place — sans instrumenter les modèles eux-mêmes.
    #
    # Sans callbacks, AUCUN coût de traçage : les représentations
    # (`inspect`, potentiellement volumineuses — documents RAG, longues
    # conversations) ne sont calculées que si un consommateur existe.
    #
    # `input` sans restriction : `In` est déduit du `Proc` seul (l'entrée
    # concrète peut être un sous-type, ex. `StringPromptValue`).
    private def run_stage(name : String, input, config : RunnableConfig?,
                          stage : Proc(In, RunnableConfig?, Out)) : Out forall In, Out
      return stage.call(input, config) unless traced?(config)

      emit_event(config, RunnableEvent::Kind::Start, name, input_repr: input.inspect)
      result = stage.call(input, config)
      emit_event(config, RunnableEvent::Kind::End, name, output_repr: result.inspect)
      result
    rescue ex : Exception
      emit_event(config, RunnableEvent::Kind::Error, name, error: ex) if traced?(config)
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
    #   d'entrée `AIMessage`, par agrégation), les tokens passent en direct
    #   à travers un canal : `(prompt | model | parser).stream` livre les
    #   deltas du modèle, parsés au fil de l'eau.
    # - Repli : `first` streame, puis `second` reçoit la valeur COMPLÈTE de
    #   `first` — UNE fois, comme `invoke`. Les émissions multiples de
    #   `first` (deltas `String` d'un `StringOutputParser` amont) sont
    #   agrégées (concaténées ; sinon, la dernière valeur) : sans cela, un
    #   maillon aval s'exécutait UNE FOIS PAR TOKEN (`... | parser |
    #   to_prompt | model2` : N appels payants ; `| size` : `[1, 1, 1]`).
    #   Contrepartie (comme LangChain.py pour une lambda) : la sortie d'un
    #   maillon aval sans sémantique delta n'est livrée qu'en fin de flux.
    def stream_into(input : Input, config : RunnableConfig?, sink : Proc(Output, Nil)) : Nil
      if @first_producer && @second_consumer
        channel = @first_chunks.call(input, config)
        begin
          @second_consume.call(channel, config, sink)
        ensure
          # Consommateur interrompu (exception du puits) : fermer le canal
          # libère le producteur — sinon sa fiber reste bloquée en
          # émission avec une connexion HTTP du pool.
          channel.close
        end
      else
        emissions = [] of Middle
        @first_stream.call(input, config, ->(middle : Middle) do
          emissions << middle
          nil
        end)
        return if emissions.empty?
        @second_stream.call(aggregate(emissions), config, sink)
      end
    end

    # Valeur complète de `first` à partir de ses émissions : concaténation
    # pour des deltas `String`, sinon la dernière (les autres maillons
    # n'émettent qu'une fois).
    private def aggregate(emissions : Array(Middle)) : Middle
      return emissions.first if emissions.size == 1
      {% if Middle == ::String %}
        emissions.join
      {% else %}
        emissions.last
      {% end %}
    end

    # Une chaîne produit des fragments ssi son DERNIER maillon en produit
    # (récursion : `(prompt | model)` streame dès que `model` streame).
    def chunk_producer? : Bool
      @second_producer
    end

    # Une chaîne d'entrée `AIMessage` consomme un flux — par agrégation
    # (cf. `consume_into`) : `(model | (lambda | lambda)).stream`
    # fonctionne. Toute autre entrée ne peut être alimentée par le flux
    # d'un modèle.
    def chunk_consumer? : Bool
      Input == AIMessage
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
      if @second_producer
        @second_chunks.call(@first_invoke.call(input, config), config)
      else
        super
      end
    end

    # Protocole consommateur — agrège le flux puis streame la suite de la
    # chaîne (dégradation propre des maillons aval sans sémantique delta).
    # Le message reconstitué porte contenu, `tool_calls` ET `usage` : la
    # suite de la chaîne voit la même chose qu'avec `invoke`.
    #
    # Garde MACRO : le corps n'est matérialisé que pour une entrée
    # `AIMessage` (sinon `stream_into(AIMessage)` serait mal typé).
    def consume_into(channel : Channel(AIMessageChunk), config : RunnableConfig?,
                     sink : Proc(Output, Nil)) : Nil
      {% if Input == ::LangChain::Core::AIMessage %}
        message = begin
          drain(channel)
        ensure
          channel.close
        end
        stream_into(message.to_message, config, sink)
      {% else %}
        raise NotImplementedError.new(
          "#{self.class} ne consomme pas de flux de fragments (entrée non AIMessage)")
      {% end %}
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
