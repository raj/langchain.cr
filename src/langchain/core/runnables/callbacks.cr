module LangChain::Core
  # LCEL lifecycle event, emitted by composed chains throughout
  # execution (tracing, metrics, logging). NB: events
  # have no correlation identifier — under concurrent `batch`,
  # nesting cannot be reordered (v1).
  struct RunnableEvent
    enum Kind
      Start # start of runnable execution (input_repr available)
      End   # successful end (output_repr available)
      Error # failure — the exception is propagated after emission
    end

    getter kind : Kind
    getter runnable : String # class name of the executed runnable
    getter tags : Array(String)
    getter metadata : Hash(String, String)
    getter input_repr : String?  # representation of the input (Start)
    getter output_repr : String? # representation of the output (End)
    getter error : Exception?    # (Error)
    getter timestamp : Time

    def initialize(@kind : Kind, @runnable : String,
                   @tags : Array(String) = [] of String,
                   @metadata : Hash(String, String) = {} of String => String,
                   @input_repr : String? = nil, @output_repr : String? = nil,
                   @error : Exception? = nil)
      @timestamp = Time.utc
    end

    def start? : Bool
      @kind.start?
    end

    def end? : Bool
      @kind.end?
    end

    def error? : Bool
      @kind.error?
    end
  end

  # Callback handler — empty `on_event` by default: implement only
  # what you are interested in.
  #
  # ```
  # class Timer < LangChain::Core::CallbackHandler
  #   def on_event(event)
  #     puts "#{event.timestamp} #{event.kind} #{event.runnable}"
  #   end
  # end
  # ```
  abstract class CallbackHandler
    def on_event(event : RunnableEvent) : Nil
    end
  end

  # Ready-to-use tracer: one line per event on STDOUT.
  class Tracer < CallbackHandler
    def on_event(event : RunnableEvent) : Nil
      payload = case event.kind
                when .start? then "in=#{event.input_repr.inspect}"
                when .end?   then "out=#{event.output_repr.inspect}"
                else              "error=#{event.error.try(&.message).inspect}"
                end
      puts "[#{event.timestamp.to_s("%H:%M:%S.%L")}] #{event.kind} #{event.runnable} #{payload}"
    end
  end
end
