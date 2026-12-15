module LangChain::Core
  # Identity parser: returns the textual content of the response as-is.
  class StringOutputParser < BaseOutputParser(String)
    def parse(text : String) : String
      text
    end

    # Delta: each chunk of the stream is emitted immediately — in a
    # `prompt | model | parser` chain, the consumer receives the model's
    # tokens as they arrive (genuine deltas, not a single emission).
    def consume_into(channel : Channel(AIMessageChunk), config : RunnableConfig?,
                     sink : Proc(String, Nil)) : Nil
      while (chunk = channel.receive?)
        content = chunk.content
        sink.call(content) unless content.empty?
      end
    ensure
      # Interrupted sink (exception): closing releases the producer fiber
      # (cf. `BaseChatModel#stream_channel`) and its HTTP connection.
      channel.close
    end
  end
end
