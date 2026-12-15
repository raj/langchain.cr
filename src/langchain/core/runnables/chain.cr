module LangChain::Core
  # Chain of two runnables composed via the `|` operator.
  #
  # ## Links captured in closures (compiler workaround)
  # The chain does NOT keep its links in ivars typed by the module
  # (`@first : Runnable(Input, Middle)`): Crystal 1.18 freezes the virtual type
  # of such an ivar on the implementations known at the first type-check. As soon as
  # a class hierarchy (parsers, models) includes
  # `Runnable(I, O)`, a generic class instantiated afterwards (a
  # `LambdaRunnable(I, O)`, another `Chain`) is dispatched as a
  # member of that hierarchy: wrong result, or even a segfault. Verified example:
  # `model | StringOutputParser` then `model | lambda(AIMessage,
  # String)` — the second `invoke` returned the parser's result.
  #
  # `initialize` is instantiated with the CONCRETE types of the links: the
  # operations are captured there in typed `Proc`s, with no subsequent
  # virtual dispatch. Streaming goes through `Proc` sinks (cf.
  # `Runnable#stream`): a homogeneous chain (`lambda(String, String) |
  # lambda(String, String)`) streams without inlining recursion.
  class Chain(Input, Middle, Output)
    include Runnable(Input, Output)

    # Class names of the links (tracing events).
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

      # `.as`: a link may return a subtype (covariance, e.g.
      # `PromptTemplate#invoke` → `StringPromptValue` for `PromptValue`).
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

    # Runs a stage while emitting Start/End (or Error then re-raising) for
    # EACH callback consumer in the config. Nested chains thus
    # produce the complete span tree: each stage, model included,
    # appears in its place — without instrumenting the models themselves.
    #
    # Without callbacks, NO tracing cost: representations
    # (`inspect`, potentially bulky — RAG documents, long
    # conversations) are only computed if a consumer exists.
    #
    # `input` without restriction: `In` is inferred from the `Proc` alone (the concrete
    # input may be a subtype, e.g. `StringPromptValue`).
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

    # Composed streaming — negotiation of a delta FAST-PATH, otherwise fallback.
    #
    # - Fast-path: if `first` produces a stream of chunks
    #   (`chunk_producer?` — models, or a chain ending in a model)
    #   and `second` consumes one (`chunk_consumer?` — parsers, or a chain
    #   with `AIMessage` input, by aggregation), tokens pass directly
    #   through a channel: `(prompt | model | parser).stream` delivers the
    #   model's deltas, parsed as they arrive.
    # - Fallback: `first` streams, then `second` receives the COMPLETE value of
    #   `first` — ONCE, like `invoke`. Multiple emissions from
    #   `first` (`String` deltas from an upstream `StringOutputParser`) are
    #   aggregated (concatenated; otherwise, the last value): without this, a
    #   downstream link ran ONCE PER TOKEN (`... | parser |
    #   to_prompt | model2`: N paid calls; `| size`: `[1, 1, 1]`).
    #   Counterpart (as in LangChain.py for a lambda): the output of a
    #   downstream link without delta semantics is only delivered at the end of the stream.
    def stream_into(input : Input, config : RunnableConfig?, sink : Proc(Output, Nil)) : Nil
      if @first_producer && @second_consumer
        channel = @first_chunks.call(input, config)
        begin
          @second_consume.call(channel, config, sink)
        ensure
          # Interrupted consumer (sink exception): closing the channel
          # releases the producer — otherwise its fiber stays blocked on
          # sending with a pooled HTTP connection.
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

    # Complete value of `first` from its emissions: concatenation
    # for `String` deltas, otherwise the last one (other links
    # only emit once).
    private def aggregate(emissions : Array(Middle)) : Middle
      return emissions.first if emissions.size == 1
      {% if Middle == ::String %}
        emissions.join
      {% else %}
        emissions.last
      {% end %}
    end

    # A chain produces chunks iff its LAST link produces them
    # (recursion: `(prompt | model)` streams as soon as `model` streams).
    def chunk_producer? : Bool
      @second_producer
    end

    # A chain with `AIMessage` input consumes a stream — by aggregation
    # (cf. `consume_into`): `(model | (lambda | lambda)).stream`
    # works. Any other input cannot be fed by a model's
    # stream.
    def chunk_consumer? : Bool
      Input == AIMessage
    end

    # Producer protocol — RELAYS the stream of the last link (upstream
    # links are invoked once: a prompt only ever has
    # one emission, no loss). Otherwise, contract fallback
    # (`super`: single emission — its macro guard only materializes
    # for an AIMessage output, a condition satisfied by construction:
    # called only if `chunk_producer?`, i.e. a chain ending in a
    # model).
    def stream_chunks_channel(input : Input,
                              config : RunnableConfig? = nil) : Channel(AIMessageChunk)
      if @second_producer
        @second_chunks.call(@first_invoke.call(input, config), config)
      else
        super
      end
    end

    # Consumer protocol — aggregates the stream then streams the rest of the
    # chain (clean degradation of downstream links without delta semantics).
    # The rebuilt message carries content, `tool_calls` AND `usage`: the
    # rest of the chain sees the same thing as with `invoke`.
    #
    # MACRO guard: the body only materializes for an `AIMessage`
    # input (otherwise `stream_into(AIMessage)` would be ill-typed).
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
          "#{self.class} does not consume a stream of chunks (non-AIMessage input)")
      {% end %}
    end

    # Aggregates a channel of chunks into a merged AIMessageChunk
    # (concatenation of the content — cf. `AIMessageChunk#+`).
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
