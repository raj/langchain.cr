module LangChain::Providers
  # Modèle Anthropic (API Messages : `POST /v1/messages`).
  #
  # Différences notables avec l'API OpenAI, gérées par cet adaptateur :
  # - le message système est un champ `system` dédié, pas un message ;
  # - le contenu est une liste de blocs (`text`, `tool_use`, `tool_result`) ;
  # - les arguments d'outils sont des objets JSON (pas des chaînes) ;
  # - `max_tokens` est requis ;
  # - en streaming, les deltas d'outils arrivent en `input_json_delta`.
  class AnthropicChatModel < Core::BaseChatModel
    API_VERSION = "2023-06-01"

    property model : String
    property max_tokens : Int32
    property temperature : Float64?
    property top_p : Float64?
    property stop_sequences : Array(String)?
    property bound_tools : Array(Core::Tool)?

    getter base_url : String
    getter pool : ClientPool
    # Revue : cf. OpenAICompatibleChatModel — getter seul.
    getter max_retries : Int32

    def initialize(
      @model : String,
      @api_key : String = ENV.fetch("ANTHROPIC_API_KEY", ""),
      @base_url : String = "https://api.anthropic.com",
      @max_tokens : Int32 = 4096,
      @temperature : Float64? = nil,
      @top_p : Float64? = nil,
      @stop_sequences : Array(String)? = nil,
      @timeout : Time::Span = 120.seconds,
      @max_retries : Int32 = 3,
    )
      @pool = ClientPool.new(URI.parse(@base_url),
        max_retries: @max_retries, timeout: @timeout)
    end

    def bind_tools(tools : Array(Core::Tool)) : Core::BaseChatModel
      clone_model = self.dup
      # Normalisation : cf. OpenAICompatibleChatModel#bind_tools
      clone_model.bound_tools = tools.map(&.as(Core::Tool))
      clone_model
    end

    # --- Contrat LCEL ---

    def invoke(input : Core::PromptValue, config : Core::RunnableConfig? = nil) : Core::AIMessage
      system, messages = convert_messages(input.to_messages)
      payload = build_payload(messages, system, stream: false)
      response = @pool.post_json("/v1/messages", payload.to_json, headers)
      parse_response(response.body)
    end

    # --- Streaming : text_delta + input_json_delta (fusion par index) ---

    def stream(messages : Array(Core::Message), &block : Core::AIMessageChunk ->) : Core::AIMessage
      system, conversation = convert_messages(messages)
      payload = build_payload(conversation, system, stream: true)
      full_content = String::Builder.new
      tool_ids = Hash(Int32, String).new
      tool_names = Hash(Int32, String).new
      tool_args = Hash(Int32, String::Builder).new

      @pool.post_stream("/v1/messages", payload.to_json, headers) do |response|
        SSEReader.each_event(response.body_io) do |event_json|
          event = JSON.parse(event_json)
          case event["type"]?.try(&.as_s?)
          when "content_block_start"
            content_block = event["content_block"]?
            next unless content_block
            next unless content_block["type"]?.try(&.as_s?) == "tool_use"
            index = event["index"].as_i
            id = content_block["id"].as_s
            name = content_block["name"].as_s
            tool_ids[index] = id
            tool_names[index] = name
            tool_args[index] ||= String::Builder.new
            yield Core::AIMessageChunk.new("", [Core::ToolCallChunk.new(
              index: index,
              id: id,
              name: name,
              arguments_delta: ""
            )])
          when "content_block_delta"
            delta = event["delta"]
            case delta["type"]?.try(&.as_s?)
            when "text_delta"
              text = delta["text"]?.try(&.as_s?).to_s
              unless text.empty?
                full_content << text
                yield Core::AIMessageChunk.new(text)
              end
            when "input_json_delta"
              index = event["index"].as_i
              partial = delta["partial_json"]?.try(&.as_s?).to_s
              (tool_args[index] ||= String::Builder.new) << partial
              yield Core::AIMessageChunk.new("", [Core::ToolCallChunk.new(
                index: index,
                id: tool_ids[index]?,
                name: tool_names[index]?,
                arguments_delta: partial
              )])
            end
          end
        end
      end

      tool_calls = tool_ids.keys.sort.map do |i|
        args = tool_args[i]?.try(&.to_s)
        Core::ToolCall.new(tool_ids[i], tool_names[i], args.nil? || args.empty? ? "{}" : args)
      end
      Core::AIMessage.new(full_content.to_s, tool_calls.empty? ? nil : tool_calls)
    end

    # --- Conversion des messages ---

    # Sépare le message système (champ dédié) et convertit le reste en blocs
    # Anthropic. Les `ToolMessage` deviennent des blocs `tool_result` dans un
    # message `user` (contrainte de l'API).
    private def convert_messages(messages : Array(Core::Message)) : Tuple(String?, Array(JSON::Any))
      system_parts = [] of String
      conversation = [] of JSON::Any
      messages.each do |message|
        case message
        when Core::SystemMessage
          system_parts << message.content
        when Core::HumanMessage
          conversation << message_entry("user", [text_block(message.content)])
        when Core::AIMessage
          blocks = [] of JSON::Any
          unless message.content.empty?
            blocks << text_block(message.content)
          end
          message.tool_calls.try &.each do |tc|
            blocks << tool_use_block(tc)
          end
          # Revue : l'API Anthropic rejette un tableau de blocs vide —
          # on émet au minimum un bloc texte (même vide).
          blocks << text_block("") if blocks.empty?
          conversation << message_entry("assistant", blocks)
        when Core::ToolMessage
          conversation << message_entry("user", [tool_result_block(message)])
        end
      end
      system = system_parts.empty? ? nil : system_parts.join("\n\n")
      {system, conversation}
    end

    private def message_entry(role : String, blocks : Array(JSON::Any)) : JSON::Any
      JSON::Any.new({
        "role"    => JSON::Any.new(role),
        "content" => JSON::Any.new(blocks),
      })
    end

    private def text_block(text : String) : JSON::Any
      JSON::Any.new({
        "type" => JSON::Any.new("text"),
        "text" => JSON::Any.new(text),
      })
    end

    private def tool_use_block(tool_call : Core::ToolCall) : JSON::Any
      args = tool_call.function.arguments.strip
      JSON::Any.new({
        "type"  => JSON::Any.new("tool_use"),
        "id"    => JSON::Any.new(tool_call.id),
        "name"  => JSON::Any.new(tool_call.function.name),
        "input" => JSON.parse(args.empty? ? "{}" : args),
      })
    end

    private def tool_result_block(message : Core::ToolMessage) : JSON::Any
      JSON::Any.new({
        "type"        => JSON::Any.new("tool_result"),
        "tool_use_id" => JSON::Any.new(message.tool_call_id),
        "content"     => JSON::Any.new(message.content),
      })
    end

    # --- Payload & headers ---

    private def build_payload(messages : Array(JSON::Any), system : String?, stream : Bool) : Hash(String, JSON::Any)
      payload = Hash(String, JSON::Any).new
      payload["model"] = JSON::Any.new(@model)
      payload["max_tokens"] = JSON::Any.new(@max_tokens.to_i64)
      payload["messages"] = JSON::Any.new(messages)
      payload["stream"] = JSON::Any.new(stream)
      if system_text = system
        payload["system"] = JSON::Any.new(system_text)
      end
      if temperature = @temperature
        payload["temperature"] = JSON::Any.new(temperature)
      end
      if top_p = @top_p
        payload["top_p"] = JSON::Any.new(top_p)
      end
      if stop_sequences = @stop_sequences
        payload["stop_sequences"] = JSON::Any.new(stop_sequences.map { |s| JSON::Any.new(s) })
      end
      if tools = @bound_tools
        payload["tools"] = JSON::Any.new(tools.map { |t| anthropic_tool_schema(t) })
      end
      payload
    end

    # Convertit le schéma OpenAI (`{type, function: {name, description, parameters}}`)
    # vers le format Anthropic (`{name, description, input_schema}`).
    private def anthropic_tool_schema(tool : Core::Tool) : JSON::Any
      JSON::Any.new({
        "name"         => JSON::Any.new(tool.name),
        "description"  => JSON::Any.new(tool.description),
        "input_schema" => tool.parameters_schema,
      })
    end

    private def headers : HTTP::Headers
      headers = HTTP::Headers.new
      headers["x-api-key"] = @api_key
      headers["anthropic-version"] = API_VERSION
      headers["Content-Type"] = "application/json"
      headers
    end

    # --- Parsing des réponses ---

    private def parse_response(body : String) : Core::AIMessage
      data = JSON.parse(body)
      text_parts = [] of String
      tool_calls = [] of Core::ToolCall
      data["content"].as_a.each do |block|
        case block["type"].as_s
        when "text"
          text_parts << block["text"].as_s
        when "tool_use"
          tool_calls << Core::ToolCall.new(
            id: block["id"].as_s,
            name: block["name"].as_s,
            arguments: block["input"].to_json
          )
        end
      end
      usage = data["usage"]?.try do |u|
        prompt = u["input_tokens"]?.try(&.as_i) || 0
        completion = u["output_tokens"]?.try(&.as_i) || 0
        Core::TokenUsage.new(
          prompt_tokens: prompt,
          completion_tokens: completion,
          total_tokens: prompt + completion
        )
      end
      Core::AIMessage.new(text_parts.join, tool_calls.empty? ? nil : tool_calls, usage)
    end
  end
end
