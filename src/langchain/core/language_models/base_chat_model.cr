require "log"

module LangChain::Core
  # LCEL contract of language models: `Runnable(PromptValue, AIMessage)`.
  #
  # `Input` = `PromptValue` (the abstract type) — Crystal generics being
  # invariant, it is this contract that allows `prompt | model | parser` to
  # compile (cf. implementation.md §2.4). Direct calling with a list of
  # messages remains available via the convenience overload.
  abstract class BaseChatModel
    include Runnable(PromptValue, AIMessage)

    class_getter logger : Log = Log.for("langchain.cr")

    # The LCEL contract: the input is a PromptValue (String or Chat).
    abstract def invoke(input : PromptValue, config : RunnableConfig? = nil) : AIMessage

    # Convenience (outside the LCEL contract): directly accepts a list of messages.
    # Annotate literals: `[msg] of Message` (invariant generics).
    def invoke(input : Array(Message), config : RunnableConfig? = nil) : AIMessage
      invoke(ChatPromptValue.new(input).as(PromptValue), config)
    end

    # Block streaming (iterator with yield). Returns the complete `AIMessage`
    # rebuilt at the end of the stream (`usage` included when the
    # provider reports it). `config`: same role as for `invoke`
    # (`timeout` applied between two reads of the stream).
    abstract def stream(messages : Array(Message), config : RunnableConfig? = nil,
                        &block : AIMessageChunk ->) : AIMessage

    # Streaming via Crystal Channel (CSP): decoupled producer/consumer.
    #
    # The channel is buffered: a slow consumer does not immediately block
    # the producer fiber. If the stream errors, the exception is NOT
    # re-raised in the fiber ("Unhandled exception in spawn", cf. Sprint 0 review
    # on batch): it is passed to the consumer via
    # `ChunkChannel#fail` — chunks already emitted are delivered, then
    # `receive?` RE-RAISES the original exception at the end of the stream (a failure
    # is never confused with a normal end).
    #
    # If the provider reports consumption, an empty TERMINAL chunk
    # carrying `usage` is emitted before closing (cf. `AIMessageChunk#usage`)
    # — the stream remains equivalent to the `AIMessage` returned by `stream`.
    #
    # WARNING: a consumer abandoning an UNFINISHED stream must
    # close the channel (`channel.close`) — otherwise the producer fiber
    # stays blocked on sending once the buffer is full.
    STREAM_CHANNEL_BUFFER = 32

    def stream_channel(messages : Array(Message),
                       config : RunnableConfig? = nil) : Channel(AIMessageChunk)
      channel = ChunkChannel.new(STREAM_CHANNEL_BUFFER)
      spawn do
        begin
          final = stream(messages, config) do |chunk|
            channel.send(chunk)
          end
          if usage = final.usage
            channel.send(AIMessageChunk.new("", usage: usage))
          end
          channel.close
        rescue Channel::ClosedError
          # The consumer abandoned the stream (channel closed on its side).
        rescue ex
          BaseChatModel.logger.debug(exception: ex) { "stream_channel: interrupted stream, error passed to the consumer" }
          channel.fail(ex)
        end
      end
      channel
    end

    # LCEL → native streaming bridge (producer protocol of `Chain#stream`):
    # chunks under a `PromptValue` input from the LCEL contract. Composed
    # chains use it to deliver the model's deltas to a
    # consumer (`consume_channel`) — e.g. `prompt | model | parser`.
    def stream_chunks_channel(input : PromptValue,
                              config : RunnableConfig? = nil) : Channel(AIMessageChunk)
      stream_channel(input.to_messages, config)
    end

    # Models are the producers of chunks in the delta protocol
    # (cf. `Runnable#chunk_producer?`).
    def chunk_producer? : Bool
      true
    end

    # Tool binding (returns a copy bound to the tools).
    #
    # `tool_choice` controls the calling policy (`nil` = let the model
    # decide, the API default behavior):
    # `ToolChoice.auto / .none / .required / .tool("name")`.
    abstract def bind_tools(tools : Array(Tool), tool_choice : ToolChoice? = nil) : BaseChatModel

    # Output format constraint (returns a copy bound to the format).
    # Concrete (not abstract) so as not to break custom models:
    # the default contract explicitly signals the lack of support.
    def with_response_format(format : ResponseFormat) : BaseChatModel
      raise NotImplementedError.new(
        "#{self.class} does not support response_format (with_response_format)")
    end
  end
end
