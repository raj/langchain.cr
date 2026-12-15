module LangChain::Core
  # Contract of a link in an LCEL chain, typed at compile time.
  #
  # The pipe operator `|` composes two runnables when the output of the first
  # exactly matches the input of the second (invariant generics):
  #
  # ```
  # chain = prompt | model | parser
  # ```
  module Runnable(Input, Output)
    abstract def invoke(input : Input, config : RunnableConfig? = nil) : Output

    DEFAULT_BATCH_CONCURRENCY = 5

    # LCEL streaming: emits 0..n chunks OF TYPE Output (block) — consumers
    # must aggregate them themselves if necessary.
    #
    # Universal fallback — a single emission with the complete result:
    # any step without delta semantics (prompts, lambdas, structured
    # output...) degrades cleanly, never fails.
    #
    # ## Delta protocol (chunks `AIMessageChunk`)
    # Only MODELS produce deltas (≠ their `AIMessage` output).
    # Composition goes through three methods with consistent defaults —
    # NB: `responds_to?` does not narrow a module type, hence
    # predicates with virtual dispatch:
    # - `chunk_producer?` — the step can produce a stream of chunks
    #   (models; chains ending in a producer, by recursion);
    # - `chunk_consumer?` — the step can consume a stream of chunks
    #   (parsers; any chain, by aggregation);
    # - `stream_chunks_channel` / `consume_channel` — the stream itself.
    # Only call the latter two if the corresponding predicate is
    # true (bodies with a macro guard only materialize for
    # producing instantiations).
    #
    # ## Explicit sinks (`stream_into` / `consume_into`)
    # `stream` and `consume_channel` are the public API, defined ONCE
    # here: they capture the block and delegate to the extension points
    # `stream_into` / `consume_into`, which receive the block as an ORDINARY
    # `Proc` ("sink"). Implementations override the latter.
    #
    # Why: a `Chain` can contain a chain of the same signature.
    # With `yield` blocks — always inlined — a homogeneous chain
    # (`lambda(String, String) | lambda(String, String)`) did not compile
    # ("recursive block expansion"). A `Proc` passed as an argument is
    # not inlined: recursion resolves as an ordinary call.
    #
    # Consequence: the block of LCEL `stream` is captured — `break` is forbidden
    # there (use `next`, or an exception to interrupt).
    # `BaseChatModel#stream(messages)` (outside LCEL) keeps the `yield`.
    def stream(input : Input, config : RunnableConfig? = nil, &block : Output ->) : Nil
      stream_into(input, config, block)
    end

    # Extension point of `stream` — default: ONE emission (`invoke`).
    def stream_into(input : Input, config : RunnableConfig?, sink : Proc(Output, Nil)) : Nil
      sink.call(invoke(input, config))
    end

    # Does the step produce a stream of `AIMessageChunk` chunks?
    def chunk_producer? : Bool
      false
    end

    # Can the step consume a stream of `AIMessageChunk` chunks?
    def chunk_consumer? : Bool
      false
    end

    # Producer protocol — called only if `chunk_producer?`.
    # Default: single-emission channel (chunk view (`AIMessageChunk`) of the
    # complete result). The macro guard only materializes this body for
    # an `AIMessage` output — a necessary condition for chunking.
    # An `invoke` failure is passed to the consumer (`ChunkChannel#fail`)
    # instead of killing the fiber.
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
            # consumer gone: nothing to pass on
          rescue ex
            channel.fail(ex)
          end
        end
        channel
      {% else %}
        raise NotImplementedError.new(
          "this step does not produce an AIMessage — no chunks to relay")
      {% end %}
    end

    # Consumer protocol — called only if `chunk_consumer?`.
    def consume_channel(channel : Channel(AIMessageChunk),
                        config : RunnableConfig? = nil, &block : Output ->) : Nil
      consume_into(channel, config, block)
    end

    # Extension point of `consume_channel`. Default: protocol
    # inconsistency (real consumers — parsers, chains — override).
    def consume_into(channel : Channel(AIMessageChunk), config : RunnableConfig?,
                     sink : Proc(Output, Nil)) : Nil
      raise NotImplementedError.new(
        "#{self.class} does not consume a stream of chunks (chunk_consumer? == false)")
    end

    # Parallel execution via Crystal Fibers, with BOUNDED concurrency.
    #
    # Error policy: all inputs are executed; if at least one
    # fails, the first exception (by increasing index) is raised at the end.
    def batch(inputs : Enumerable(Input), config : RunnableConfig? = nil) : Array(Output)
      limit = config.try(&.max_concurrency) || DEFAULT_BATCH_CONCURRENCY
      # A bound < 1 would grant no token: guaranteed deadlock.
      if limit < 1
        raise ArgumentError.new("max_concurrency must be at least 1 (got: #{limit})")
      end
      permits = Channel(Nil).new(limit)
      limit.times { permits.send(nil) }

      items = inputs.to_a
      channel = Channel(Tuple(Int32, Output | Exception)).new

      items.each_with_index do |item, idx|
        permits.receive # wait for a token: concurrency never exceeds `limit`
        spawn do
          value : Output | Exception = begin
            invoke(item, config)
          rescue ex : Exception
            ex # propagated to the caller via the channel, without killing the fiber
          end
          # NB: release the token BEFORE sending the result. Otherwise, as soon as
          # items.size > limit, the main thread blocks on permits.receive while
          # the fiber blocks on channel.send (unbuffered channel) — circular
          # wait (deadlock observed by the `bounds concurrency` spec).
          permits.send(nil)
          channel.send({idx, value})
        end
      end

      # Result wrapped in a Tuple: `nil` marks an unfilled
      # slot WITHOUT being confused with a legitimate `nil` result (nilable
      # output).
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

    # Pipe operator `|` overload.
    def |(other : Runnable(Output, NextOutput)) forall NextOutput
      Chain(Input, Output, NextOutput).new(self, other)
    end
  end
end
