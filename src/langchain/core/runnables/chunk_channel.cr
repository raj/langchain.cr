module LangChain::Core
  # `AIMessageChunk` channel CARRYING AN ERROR — transport of
  # streaming (`BaseChatModel#stream_channel`, delta protocol of
  # `Chain#stream`).
  #
  # A stream failing in the producer fiber cannot raise in the
  # consumer (re-raising it in the fiber would kill the process): the
  # producer remembers the exception then closes the channel (`fail`). The
  # consumer first receives all chunks already emitted, then
  # the ORIGINAL exception is re-raised at the end of the stream, where `receive?`
  # would have returned `nil` — a failure is no longer confused with a
  # normal end.
  #
  # Subclass of `Channel(AIMessageChunk)`: the public signatures
  # (`Channel(AIMessageChunk)`) and `while chunk = ch.receive?` loops
  # remain unchanged.
  #
  # NB: the error is not visible via `select` (internal channel
  # actions) — only via `receive` / `receive?`.
  class ChunkChannel < Channel(AIMessageChunk)
    @error : Exception?

    # Exception that interrupted the stream (`nil` if normal end or in progress).
    def error : Exception?
      @error
    end

    # Closes the channel while remembering the cause of the failure.
    def fail(ex : Exception) : Nil
      @error = ex
      close
    end

    # Next chunk; `nil` at a normal end of stream; RE-RAISES the producer's
    # exception if the stream failed.
    def receive? : AIMessageChunk?
      chunk = super
      if chunk.nil? && (ex = @error)
        raise ex
      end
      chunk
    end

    # Like `Channel#receive`, but re-raises the producer's error rather
    # than `Channel::ClosedError`.
    def receive : AIMessageChunk
      receive? || raise ClosedError.new
    end
  end
end
