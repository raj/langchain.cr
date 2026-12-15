module LangChain::Providers
  # Reassembly of streamed tool-call fragments, shared by
  # OpenAI-compatible and Anthropic providers.
  #
  # A call's `id`/`name` only arrive on the first fragment of its
  # index; arguments are concatenated fragment after fragment. At the end
  # of the stream, `to_tool_calls` rebuilds the complete calls sorted by index.
  #
  # Some providers (Ollama, vLLM) emit NO argument
  # fragments at all: their calls then receive `"{}"` by default.
  class StreamingToolCallAccumulator
    @ids = Hash(Int32, String).new
    @names = Hash(Int32, String).new
    @args = Hash(Int32, String::Builder).new

    # Declares the start of a tool call (id and name known — Anthropic format
    # `content_block_start` of type `tool_use`).
    def start(index : Int32, id : String, name : String) : Nil
      @ids[index] = id
      @names[index] = name
      @args[index] ||= String::Builder.new
    end

    # Selectively updates from a fragment (OpenAI format: each field
    # is optional, `id`/`name` only on the first fragment).
    def update(index : Int32, id : String?, name : String?, arguments_delta : String?) : Nil
      @ids[index] = id if id
      @names[index] = name if name
      if delta = arguments_delta
        append_arguments(index, delta)
      else
        @args[index] ||= String::Builder.new
      end
    end

    # Concatenates an arguments fragment for an already-declared call.
    def append_arguments(index : Int32, arguments_delta : String) : Nil
      (@args[index] ||= String::Builder.new) << arguments_delta
    end

    def id?(index : Int32) : String?
      @ids[index]?
    end

    def name?(index : Int32) : String?
      @names[index]?
    end

    def empty? : Bool
      @ids.empty? && @names.empty? && @args.empty?
    end

    # Complete calls sorted by index (arguments `"{}"` if never fragmented).
    # A call WITHOUT a name is unusable: `MalformedResponseError` (rather than
    # a raw `KeyError`); a missing id — some compatible endpoints
    # omit it — is synthesized (`call_<index>`).
    def to_tool_calls : Array(Core::ToolCall)
      indexes = (@ids.keys + @names.keys + @args.keys).uniq.sort
      indexes.map do |index|
        name = @names[index]?
        unless name
          raise Errors::MalformedResponseError.new(
            "streamed tool_call without function.name (index #{index})", "")
        end
        Core::ToolCall.new(@ids[index]? || "call_#{index}", name, final_arguments(@args[index]?))
      end
    end

    private def final_arguments(builder : String::Builder?) : String
      args = builder.try(&.to_s)
      args.nil? || args.blank? ? "{}" : args
    end
  end
end
