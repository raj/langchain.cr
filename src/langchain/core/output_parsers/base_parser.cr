module LangChain::Core
  # Base of output parsers: consumes an `AIMessage` (end of the LCEL chain
  # `prompt | model | parser`) and extracts a typed value via `parse`.
  abstract class BaseOutputParser(T)
    include Runnable(AIMessage, T)

    def invoke(input : AIMessage, config : RunnableConfig? = nil) : T
      parse(input.content)
    end

    # Parses the raw text of the model response.
    abstract def parse(text : String) : T

    # Parsers consume streams of chunks from the delta protocol
    # (cf. `Runnable#chunk_consumer?`).
    def chunk_consumer? : Bool
      true
    end

    # Consumer of the delta protocol of `Chain#stream`: parses a STREAM of
    # model chunks as they arrive.
    #
    # Default (JSON and typed parsers): aggregates the chunks then ONE
    # final emission (a partial JSON cannot be parsed). Parsing errors
    # are normalized by `parse` (`OutputParserError`); an interrupted
    # stream (channel closed prematurely) delivers a partial aggregate —
    # deltas already emitted to the consumer remain valid.
    def consume_into(channel : Channel(AIMessageChunk), config : RunnableConfig?,
                     sink : Proc(T, Nil)) : Nil
      aggregated = begin
        drain(channel)
      ensure
        channel.close # interruption: releases the producer
      end
      sink.call(parse(aggregated.content))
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
