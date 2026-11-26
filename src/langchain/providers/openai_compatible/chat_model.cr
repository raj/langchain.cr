module LangChain::Providers
  # Modèle de chat pour tout endpoint compatible OpenAI
  # (`POST {base_url}/chat/completions`).
  #
  # Couvre OpenAI, DeepSeek, Groq, vLLM et Ollama `/v1` par simple changement
  # de `base_url`. OpenRouter :
  #
  # ```
  # OpenAICompatibleChatModel.new("anthropic/claude-…",
  #   base_url: "https://openrouter.ai/api/v1",
  #   api_key: ENV["OPENROUTER_API_KEY"])
  # ```
  #
  # `temperature` (comme `max_tokens`, `top_p`, `stop`) n'est envoyé que
  # s'il est défini : les modèles de raisonnement (OpenAI o-series, gpt-5)
  # rejettent toute température ≠ défaut — `nil` laisse le défaut de l'API.
  #
  # `stream_usage` (défaut `true`) demande la consommation de tokens en fin
  # de flux (`stream_options.include_usage`) : l'`AIMessage` retourné par
  # `stream` porte alors `usage`. À désactiver pour un endpoint compatible
  # qui refuserait `stream_options`.
  class OpenAICompatibleChatModel < Core::BaseChatModel
    property model : String
    property temperature : Float64?
    property max_tokens : Int32?
    property top_p : Float64?
    property stop : Array(String)?
    property bound_tools : Array(Core::Tool)?
    property tool_choice : Core::ToolChoice?
    property response_format : Core::ResponseFormat?
    property stream_usage : Bool

    getter base_url : String
    getter client : OpenAICompatible::Client
    # Revue : capturé à la construction par le client (une mutation post-init
    # ne se propagerait pas) — getter seul, paramètre du constructeur.
    getter max_retries : Int32

    def initialize(
      @model : String,
      @api_key : String = ENV.fetch("OPENAI_API_KEY", ""),
      @base_url : String = "https://api.openai.com/v1",
      @temperature : Float64? = nil,
      @max_tokens : Int32? = nil,
      @top_p : Float64? = nil,
      @stop : Array(String)? = nil,
      @timeout : Time::Span = 120.seconds,
      @max_retries : Int32 = 3,
      @stream_usage : Bool = true,
    )
      @client = OpenAICompatible::Client.new(
        URI.parse(@base_url), @api_key,
        max_retries: @max_retries, timeout: @timeout
      )
    end

    # Retourne une copie liée aux outils donnés (le modèle d'origine est inchangé).
    # Normalise en Array(Core::Tool) : `bind_tools([MyTool.new])` passe un
    # Array du sous-type (générics invariants).
    #
    # `tool_choice` contrôle la politique d'appel (cf. `Core::ToolChoice`) ;
    # `nil` laisse le défaut de l'API (le modèle décide).
    def bind_tools(tools : Array(Core::Tool), tool_choice : Core::ToolChoice? = nil) : Core::BaseChatModel
      clone_model = self.dup
      clone_model.bound_tools = tools.map(&.as(Core::Tool))
      clone_model.tool_choice = tool_choice
      clone_model
    end

    # Contrainte de sortie : `json_object` (JSON mode) ou `json_schema`
    # (Structured Outputs, strictifié automatiquement si `strict`).
    # NB (JSON mode) : le mot « JSON » doit figurer dans les messages.
    def with_response_format(format : Core::ResponseFormat) : Core::BaseChatModel
      clone_model = self.dup
      clone_model.response_format = format
      clone_model
    end

    # --- Contrat LCEL (cf. BaseChatModel) ---

    def invoke(input : Core::PromptValue, config : Core::RunnableConfig? = nil) : Core::AIMessage
      payload = build_payload(input.to_messages, stream: false)
      response = @client.post_json("/chat/completions", payload.to_json,
        timeout: config.try(&.timeout))
      parse_chat_response(response.body)
    end

    # --- Streaming : texte ET tool_calls (fusion par index) ---
    #
    # Les `id`/`name` n'arrivent que sur le premier fragment de chaque appel
    # d'outil ; les arguments sont concaténés fragment par fragment.

    def stream(messages : Array(Core::Message), config : Core::RunnableConfig? = nil,
               &block : Core::AIMessageChunk ->) : Core::AIMessage
      payload = build_payload(messages, stream: true)
      full_content = String::Builder.new
      tool_acc = StreamingToolCallAccumulator.new
      usage = nil

      @client.post_stream("/chat/completions", payload.to_json,
        timeout: config.try(&.timeout)) do |response|
        SSEReader.each_event(response.body_io) do |event_json|
          event = JSON.parse(event_json)
          # Erreur signalée en cours de flux : jamais de réponse tronquée
          # présentée comme un succès.
          StreamErrors.raise_if_error!(event)
          # `include_usage` : dernier événement, `choices` vide.
          if raw_usage = event["usage"]?
            usage = parse_usage(raw_usage) if raw_usage.as_h?
          end
          delta = event["choices"]?.try(&.as_a?).try(&.first?).try(&.["delta"]?)
          next unless delta

          if text = delta["content"]?.try(&.as_s?)
            unless text.empty?
              full_content << text
              yield Core::AIMessageChunk.new(text)
            end
          end

          if tool_calls = delta["tool_calls"]?.try(&.as_a?)
            chunks = Array(Core::ToolCallChunk).new
            tool_calls.each_with_index do |tc, position|
              # `index` absent (certains endpoints compatibles) : position.
              index = tc["index"]?.try(&.as_i?) || position
              function = tc["function"]?
              id = tc["id"]?.try(&.as_s?)
              name = function.try(&.["name"]?).try(&.as_s?)
              arguments_delta = function.try(&.["arguments"]?).try(&.as_s?)
              tool_acc.update(index, id, name, arguments_delta)
              chunks << Core::ToolCallChunk.new(
                index: index,
                id: tool_acc.id?(index),
                name: tool_acc.name?(index),
                arguments_delta: arguments_delta
              )
            end
            yield Core::AIMessageChunk.new("", chunks) unless chunks.empty?
          end
        end
      end

      tool_calls = tool_acc.to_tool_calls
      Core::AIMessage.new(full_content.to_s, tool_calls.empty? ? nil : tool_calls, usage)
    end

    # Clé du plafond de tokens générés. Les endpoints compatibles attendent
    # `max_tokens` ; `OpenAIChatModel` surcharge en `max_completion_tokens`
    # (`max_tokens` est déprécié et refusé par les modèles de raisonnement).
    protected def max_tokens_key : String
      "max_tokens"
    end

    # --- Construction du payload ---

    private def build_payload(messages : Array(Core::Message), stream : Bool) : Hash(String, JSON::Any)
      payload = Hash(String, JSON::Any).new
      payload["model"] = JSON::Any.new(@model)
      payload["stream"] = JSON::Any.new(stream)
      if stream && @stream_usage
        payload["stream_options"] = JSON::Any.new({"include_usage" => JSON::Any.new(true)})
      end
      if temperature = @temperature
        payload["temperature"] = JSON::Any.new(temperature)
      end
      payload["messages"] = JSON::Any.new(messages.map { |m| serialize_message(m) })
      # Garde via variable locale : `... if @ivar` seul ne rétrécit pas le
      # type nilable dans l'expression (constaté à la compilation).
      if max_tokens = @max_tokens
        payload[max_tokens_key] = JSON::Any.new(max_tokens)
      end
      if top_p = @top_p
        payload["top_p"] = JSON::Any.new(top_p)
      end
      if stop = @stop
        payload["stop"] = JSON::Any.new(stop.map { |s| JSON::Any.new(s) })
      end
      # Liste vide (agent sans outils, serveur MCP vide) : `"tools": []` est
      # rejeté par l'API — rien n'est émis, l'appel devient un chat simple.
      if (tools = @bound_tools) && !tools.empty?
        payload["tools"] = JSON::Any.new(tools.map { |t| JSON.parse(t.to_openai_schema.to_json) })
        if choice = @tool_choice
          payload["tool_choice"] = serialize_tool_choice(choice, tools)
          # OpenAI : paramètre TOP-LEVEL (pas imbriqué dans tool_choice).
          # Émis seulement si un choix est exprimé — cf. Core::ToolChoice.
          if choice.disable_parallel_tool_use
            payload["parallel_tool_calls"] = JSON::Any.new(false)
          end
        end
      elsif (choice = @tool_choice) && !choice.none?
        raise ArgumentError.new(
          "tool_choice exige des outils liés : passez-les à bind_tools(tools, tool_choice)")
      end
      if format = @response_format
        case format.kind
        in .text?
          # pas de contrainte
        in .json_object?
          payload["response_format"] = JSON::Any.new({
            "type" => JSON::Any.new("json_object"),
          } of String => JSON::Any)
        in .json_schema?
          schema = format.strict ? Core::JsonSchemaStrictifier.strictify(format.schema.not_nil!) : format.schema.not_nil!
          payload["response_format"] = JSON::Any.new({
            "type"        => JSON::Any.new("json_schema"),
            "json_schema" => JSON::Any.new({
              "name"   => JSON::Any.new(format.schema_name),
              "schema" => schema,
              "strict" => JSON::Any.new(format.strict),
            } of String => JSON::Any),
          } of String => JSON::Any)
        end
      end
      payload
    end

    # Format OpenAI « Tools » : "auto" / "none" / "required", ou fonction
    # précise forcée. Valide au passage qu'un outil forcé est bien lié —
    # l'API répondrait sinon par un 400 peu lisible.
    private def serialize_tool_choice(choice : Core::ToolChoice, tools : Array(Core::Tool)) : JSON::Any
      case choice.kind
      in .auto?
        JSON::Any.new("auto")
      in .none?
        JSON::Any.new("none")
      in .required?
        JSON::Any.new("required")
      in .tool?
        name = choice.tool_name.not_nil!
        unless tools.any? { |tool| tool.name == name }
          raise ArgumentError.new(
            "tool_choice force l'outil '#{name}' mais il n'est pas lié (bind_tools)")
        end
        JSON.parse(%({"type": "function", "function": {"name": #{name.to_json}}}))
      end
    end

    # Sérialise un Message vers le format OpenAI (dispatch sur le type dynamique).
    private def serialize_message(message : Core::Message) : JSON::Any
      base = {
        "role"    => JSON::Any.new(message.role.to_s),
        "content" => JSON::Any.new(message.content),
      }
      case message
      when Core::AIMessage
        if message.has_tool_calls?
          base["tool_calls"] = JSON::Any.new(
            message.tool_calls.not_nil!.map { |tc| JSON.parse(tc.to_json) }
          )
        end
      when Core::ToolMessage
        base["tool_call_id"] = JSON::Any.new(message.tool_call_id)
      end
      JSON::Any.new(base)
    end

    # --- Parsing des réponses ---

    # Défensif : un statut 2xx ne garantit pas un corps OpenAI valide (proxys,
    # passerelles d'entreprise, ...). Toute structure inattendue est
    # normalisée en `Errors::MalformedResponseError` plutôt qu'en
    # `KeyError`/`TypeCastError` bruts.
    private def parse_chat_response(body : String) : Core::AIMessage
      begin
        data = JSON.parse(body)
      rescue ex : JSON::ParseException
        raise Errors::MalformedResponseError.new("Corps de réponse non JSON", body)
      end
      message = data["choices"]?.try(&.as_a?).try(&.first?).try(&.["message"]?)
      unless message
        raise Errors::MalformedResponseError.new("Réponse sans choices[0].message", body)
      end
      content = message["content"]?.try(&.as_s?) || ""
      tool_calls = message["tool_calls"]?.try(&.as_a?).try &.map do |tc|
        id = tc["id"]?.try(&.as_s?)
        name = tc["function"]?.try(&.["name"]?).try(&.as_s?)
        unless id && name
          raise Errors::MalformedResponseError.new("tool_call sans id ou function.name", body)
        end
        # Arguments vides (`""`, outil sans paramètre) → `"{}"`, comme le
        # chemin streaming : `from_json("")` échouerait.
        arguments = tc["function"]["arguments"]?.try(&.as_s?)
        Core::ToolCall.new(
          id: id,
          name: name,
          arguments: arguments.nil? || arguments.blank? ? "{}" : arguments
        )
      end
      usage = data["usage"]?.try { |u| parse_usage(u) if u.as_h? }
      Core::AIMessage.new(content, tool_calls, usage)
    end

    private def parse_usage(raw : JSON::Any) : Core::TokenUsage
      Core::TokenUsage.new(
        prompt_tokens: raw["prompt_tokens"]?.try(&.as_i?) || 0,
        completion_tokens: raw["completion_tokens"]?.try(&.as_i?) || 0,
        total_tokens: raw["total_tokens"]?.try(&.as_i?) || 0
      )
    end
  end
end
