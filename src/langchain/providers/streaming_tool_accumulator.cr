module LangChain::Providers
  # Refusion des fragments d'appels d'outils reçus en streaming, partagée par
  # les providers OpenAI-compatibles et Anthropic.
  #
  # Les `id`/`name` d'un appel n'arrivent que sur le premier fragment de son
  # index ; les arguments se concatènent fragment après fragment. À l'issue
  # du flux, `to_tool_calls` reconstruit les appels complets triés par index.
  #
  # Certains fournisseurs (Ollama, vLLM) n'émettent AUCUN fragment
  # d'arguments : leurs appels reçoivent alors `"{}"` par défaut.
  class StreamingToolCallAccumulator
    @ids = Hash(Int32, String).new
    @names = Hash(Int32, String).new
    @args = Hash(Int32, String::Builder).new

    # Déclare le début d'un appel d'outil (id et name connus — format
    # Anthropic `content_block_start` de type `tool_use`).
    def start(index : Int32, id : String, name : String) : Nil
      @ids[index] = id
      @names[index] = name
      @args[index] ||= String::Builder.new
    end

    # Met à jour sélectivement un fragment (format OpenAI : chaque champ
    # est optionnel, `id`/`name` seulement sur le premier fragment).
    def update(index : Int32, id : String?, name : String?, arguments_delta : String?) : Nil
      @ids[index] = id if id
      @names[index] = name if name
      if delta = arguments_delta
        append_arguments(index, delta)
      else
        @args[index] ||= String::Builder.new
      end
    end

    # Concatène un fragment d'arguments pour un appel déjà déclaré.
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

    # Appels complets triés par index (arguments `"{}"` si jamais fragmentés).
    # Un appel SANS nom est inexploitable : `MalformedResponseError` (et non
    # une `KeyError` brute) ; un id manquant — certains endpoints
    # compatibles l'omettent — est synthétisé (`call_<index>`).
    def to_tool_calls : Array(Core::ToolCall)
      indexes = (@ids.keys + @names.keys + @args.keys).uniq.sort
      indexes.map do |index|
        name = @names[index]?
        unless name
          raise Errors::MalformedResponseError.new(
            "tool_call streamé sans function.name (index #{index})", "")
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
