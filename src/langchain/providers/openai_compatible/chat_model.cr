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
  class OpenAICompatibleChatModel < Core::BaseChatModel
    property model : String
    property temperature : Float64
    property max_tokens : Int32?
    property top_p : Float64?
    property stop : Array(String)?
    property bound_tools : Array(Core::Tool)?

    getter base_url : String
    getter client : OpenAICompatible::Client
    # Revue : capturé à la construction par le client (une mutation post-init
    # ne se propagerait pas) — getter seul, paramètre du constructeur.
    getter max_retries : Int32

    def initialize(
      @model : String,
      @api_key : String = ENV.fetch("OPENAI_API_KEY", ""),
      @base_url : String = "https://api.openai.com/v1",
      @temperature : Float64 = 0.7,
      @max_tokens : Int32? = nil,
      @top_p : Float64? = nil,
      @stop : Array(String)? = nil,
      @timeout : Time::Span = 120.seconds,
      @max_retries : Int32 = 3,
    )
      @client = OpenAICompatible::Client.new(
        URI.parse(@base_url), @api_key,
        max_retries: @max_retries, timeout: @timeout
      )
    end

    # Retourne une copie liée aux outils donnés (le modèle d'origine est inchangé).
    # Normalise en Array(Core::Tool) : `bind_tools([MyTool.new])` passe un
    # Array du sous-type (générics invariants).
    def bind_tools(tools : Array(Core::Tool)) : Core::BaseChatModel
      clone_model = self.dup
      clone_model.bound_tools = tools.map(&.as(Core::Tool))
      clone_model
    end

    # --- Contrat LCEL (cf. BaseChatModel) ---

    def invoke(input : Core::PromptValue, config : Core::RunnableConfig? = nil) : Core::AIMessage
      payload = build_payload(input.to_messages, stream: false)
      response = @client.post_json("/chat/completions", payload.to_json)
      parse_chat_response(response.body)
    end

    # --- Streaming : texte ET tool_calls (fusion par index) ---
    #
    # Les `id`/`name` n'arrivent que sur le premier fragment de chaque appel
    # d'outil ; les arguments sont concaténés fragment par fragment.

    def stream(messages : Array(Core::Message), &block : Core::AIMessageChunk ->) : Core::AIMessage
      payload = build_payload(messages, stream: true)
      full_content = String::Builder.new
      tool_ids = Hash(Int32, String).new
      tool_names = Hash(Int32, String).new
      tool_args = Hash(Int32, String::Builder).new

      @client.post_stream("/chat/completions", payload.to_json) do |response|
        SSEReader.each_event(response.body_io) do |event_json|
          event = JSON.parse(event_json)
          delta = event["choices"]?.try(&.[0]?).try(&.["delta"]?)
          next unless delta

          if text = delta["content"]?.try(&.as_s?)
            unless text.empty?
              full_content << text
              yield Core::AIMessageChunk.new(text)
            end
          end

          if tool_calls = delta["tool_calls"]?.try(&.as_a?)
            chunks = Array(Core::ToolCallChunk).new
            tool_calls.each do |tc|
              index = tc["index"].as_i
              if id = tc["id"]?.try(&.as_s?)
                tool_ids[index] = id
              end
              if fn = tc["function"]?
                if name = fn["name"]?.try(&.as_s?)
                  tool_names[index] = name
                end
                if args = fn["arguments"]?.try(&.as_s?)
                  (tool_args[index] ||= String::Builder.new) << args
                end
              end
              chunks << Core::ToolCallChunk.new(
                index: index,
                id: tool_ids[index]?,
                name: tool_names[index]?,
                arguments_delta: tc["function"]?.try(&.["arguments"]?).try(&.as_s?)
              )
            end
            yield Core::AIMessageChunk.new("", chunks) unless chunks.empty?
          end
        end
      end

      tool_calls = tool_ids.keys.sort.map do |i|
        Core::ToolCall.new(tool_ids[i], tool_names[i], final_arguments(tool_args[i]?))
      end
      Core::AIMessage.new(full_content.to_s, tool_calls.empty? ? nil : tool_calls)
    end

    # --- Construction du payload ---

    private def build_payload(messages : Array(Core::Message), stream : Bool) : Hash(String, JSON::Any)
      payload = Hash(String, JSON::Any).new
      payload["model"] = JSON::Any.new(@model)
      payload["temperature"] = JSON::Any.new(@temperature)
      payload["stream"] = JSON::Any.new(stream)
      payload["messages"] = JSON::Any.new(messages.map { |m| serialize_message(m) })
      # Garde via variable locale : `... if @ivar` seul ne rétrécit pas le
      # type nilable dans l'expression (constaté à la compilation).
      if max_tokens = @max_tokens
        payload["max_tokens"] = JSON::Any.new(max_tokens)
      end
      if top_p = @top_p
        payload["top_p"] = JSON::Any.new(top_p)
      end
      if stop = @stop
        payload["stop"] = JSON::Any.new(stop.map { |s| JSON::Any.new(s) })
      end
      if tools = @bound_tools
        payload["tools"] = JSON::Any.new(tools.map { |t| JSON.parse(t.to_openai_schema.to_json) })
      end
      payload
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

    private def parse_chat_response(body : String) : Core::AIMessage
      data = JSON.parse(body)
      message = data["choices"][0]["message"]
      content = message["content"]?.try(&.as_s?) || ""
      tool_calls = message["tool_calls"]?.try(&.as_a?).try &.map do |tc|
        Core::ToolCall.new(
          id: tc["id"].as_s,
          name: tc["function"]["name"].as_s,
          arguments: tc["function"]["arguments"]?.try(&.as_s?) || "{}"
        )
      end
      usage = data["usage"]?.try do |u|
        Core::TokenUsage.new(
          prompt_tokens: u["prompt_tokens"]?.try(&.as_i) || 0,
          completion_tokens: u["completion_tokens"]?.try(&.as_i) || 0,
          total_tokens: u["total_tokens"]?.try(&.as_i) || 0
        )
      end
      Core::AIMessage.new(content, tool_calls, usage)
    end

    # Arguments finaux d'un appel d'outil reconstitué du streaming.
    # Ollama/vLLM n'émettent parfois aucun fragment d'arguments : défaut "{}".
    private def final_arguments(builder : String::Builder?) : String
      args = builder.try(&.to_s)
      args.nil? || args.empty? ? "{}" : args
    end
  end
end
