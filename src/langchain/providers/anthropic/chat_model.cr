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
    # Sorties structurées (`output_config.format`) : exige cette version
    # d'API (la constante historique 2023-06-01 ne la connaît pas).
    # Propriété surchargeable — un gateway privé peut pinner l'ancienne.
    property api_version : String

    DEFAULT_API_VERSION = "2026-10-21"

    property model : String
    property max_tokens : Int32
    property temperature : Float64?
    property top_p : Float64?
    property stop_sequences : Array(String)?
    property bound_tools : Array(Core::Tool)?
    property tool_choice : Core::ToolChoice?

    # Contrainte de sortie : `JsonSchema` uniquement (via `output_config`).
    # `JsonObject` n'a pas d'équivalent Anthropic → ArgumentError au moment
    # de la configuration (setter validé, y compris via with_response_format).
    property response_format : Core::ResponseFormat?

    def response_format=(format : Core::ResponseFormat?)
      if format.try(&.json_object?)
        raise ArgumentError.new(
          "L'API Anthropic n'a pas de JSON mode générique : utilisez ResponseFormat.json_schema"
        )
      end
      @response_format = format
    end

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
      api_version : String = DEFAULT_API_VERSION,
    )
      @api_version = api_version
      @pool = ClientPool.new(URI.parse(@base_url),
        max_retries: @max_retries, timeout: @timeout)
    end

    # Retourne une copie liée aux outils donnés (le modèle d'origine est inchangé).
    # Normalisation : cf. OpenAICompatibleChatModel#bind_tools.
    #
    # `tool_choice` contrôle la politique d'appel (cf. `Core::ToolChoice`) ;
    # `ToolChoice.none` → `{"type":"none"}`, outils conservés (requis dès
    # que la conversation contient des blocs tool_use / tool_result).
    def bind_tools(tools : Array(Core::Tool), tool_choice : Core::ToolChoice? = nil) : Core::BaseChatModel
      clone_model = self.dup
      clone_model.bound_tools = tools.map(&.as(Core::Tool))
      clone_model.tool_choice = tool_choice
      clone_model
    end

    # Contrainte de sortie : `JsonSchema` (toujours strictifié — l'API
    # exige `additionalProperties: false` et `required` complet).
    def with_response_format(format : Core::ResponseFormat) : Core::BaseChatModel
      clone_model = self.dup
      clone_model.response_format = format # setter validé (json_object → ArgumentError)
      clone_model
    end

    # --- Contrat LCEL ---

    def invoke(input : Core::PromptValue, config : Core::RunnableConfig? = nil) : Core::AIMessage
      system, messages = convert_messages(input.to_messages)
      payload = build_payload(messages, system, stream: false)
      response = @pool.post_json("/v1/messages", payload.to_json, headers,
        timeout: config.try(&.timeout))
      parse_response(response.body)
    rescue ex : Errors::AuthenticationError
      raise Errors::AuthenticationError.new(ex.status_code, "#{ex.message}#{auth_hint}")
    end

    # --- Streaming : text_delta + input_json_delta (fusion par index) ---

    # Événements d'erreur (`{"type":"error"}`, p.ex. `overloaded_error`)
    # levés en erreur typée — jamais de réponse tronquée présentée comme un
    # succès. `usage` : `input_tokens` de `message_start` + `output_tokens`
    # (cumulés) du dernier `message_delta`.
    def stream(messages : Array(Core::Message), config : Core::RunnableConfig? = nil,
               &block : Core::AIMessageChunk ->) : Core::AIMessage
      system, conversation = convert_messages(messages)
      payload = build_payload(conversation, system, stream: true)
      full_content = String::Builder.new
      tool_acc = StreamingToolCallAccumulator.new
      input_tokens = nil
      output_tokens = nil

      @pool.post_stream("/v1/messages", payload.to_json, headers,
        timeout: config.try(&.timeout)) do |response|
        SSEReader.each_event(response.body_io) do |event_json|
          event = JSON.parse(event_json)
          case event["type"]?.try(&.as_s?)
          when "error"
            StreamErrors.raise_if_error!(event)
            raise Errors::APIError.new(500, "Erreur en cours de flux : #{event_json}")
          when "message_start"
            if tokens = event["message"]?.try(&.["usage"]?).try(&.["input_tokens"]?).try(&.as_i?)
              input_tokens = tokens
            end
          when "message_delta"
            if tokens = event["usage"]?.try(&.["output_tokens"]?).try(&.as_i?)
              output_tokens = tokens
            end
          when "content_block_start"
            content_block = event["content_block"]?
            next unless content_block
            next unless content_block["type"]?.try(&.as_s?) == "tool_use"
            index = event["index"].as_i
            id = content_block["id"].as_s
            name = content_block["name"].as_s
            tool_acc.start(index, id, name)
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
              tool_acc.append_arguments(index, partial)
              yield Core::AIMessageChunk.new("", [Core::ToolCallChunk.new(
                index: index,
                id: tool_acc.id?(index),
                name: tool_acc.name?(index),
                arguments_delta: partial
              )])
            end
          end
        end
      end

      tool_calls = tool_acc.to_tool_calls
      usage = if input_tokens || output_tokens
                prompt = input_tokens || 0
                completion = output_tokens || 0
                Core::TokenUsage.new(prompt_tokens: prompt, completion_tokens: completion,
                  total_tokens: prompt + completion)
              end
      Core::AIMessage.new(full_content.to_s, tool_calls.empty? ? nil : tool_calls, usage)
    rescue ex : Errors::AuthenticationError
      raise Errors::AuthenticationError.new(ex.status_code, "#{ex.message}#{auth_hint}")
    end

    # --- Conversion des messages ---

    # Sépare le message système (champ dédié) et convertit le reste en blocs
    # Anthropic. Les `ToolMessage` deviennent des blocs `tool_result` dans un
    # message `user` (contrainte de l'API) ; les tool_result CONSÉCUTIFS —
    # appels d'outils parallèles — sont regroupés dans un SEUL message user,
    # comme le recommande l'API Anthropic.
    private def convert_messages(messages : Array(Core::Message)) : Tuple(String?, Array(JSON::Any))
      system_parts = [] of String
      conversation = [] of JSON::Any
      pending_results = [] of JSON::Any

      messages.each do |message|
        if message.is_a?(Core::ToolMessage)
          pending_results << tool_result_block(message)
          next
        end
        flush_tool_results!(conversation, pending_results)
        case message
        when Core::SystemMessage
          system_parts << message.content
        when Core::HumanMessage
          conversation << message_entry("user", [text_block(message.content)])
        when Core::AIMessage
          # Réponse vide (ni texte ni outil — Claude peut finir un tour sans
          # contenu) : un bloc texte vide est rejeté (400 « text content
          # blocks must be non-empty »). Le message est omis ; l'API
          # fusionne les tours consécutifs de même rôle.
          blocks = assistant_blocks(message)
          conversation << message_entry("assistant", blocks) unless blocks.empty?
        end
      end
      flush_tool_results!(conversation, pending_results)
      system = system_parts.empty? ? nil : system_parts.join("\n\n")
      {system, conversation}
    end

    # Vide le tampon de tool_result dans UN message user (aucun message
    # user parasite entre deux résultats d'outils consécutifs).
    private def flush_tool_results!(conversation : Array(JSON::Any), pending : Array(JSON::Any)) : Nil
      return if pending.empty?
      conversation << message_entry("user", pending.dup)
      pending.clear
    end

    private def assistant_blocks(message : Core::AIMessage) : Array(JSON::Any)
      blocks = [] of JSON::Any
      unless message.content.empty?
        blocks << text_block(message.content)
      end
      message.tool_calls.try &.each do |tc|
        blocks << tool_use_block(tc)
      end
      blocks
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
      input = begin
        JSON.parse(args.empty? ? "{}" : args)
      rescue ex : JSON::ParseException
        # Arguments invalides émis par le modèle : objet vide plutôt
        # qu'exception (le modèle les reformulera au tour suivant).
        JSON.parse("{}")
      end
      JSON::Any.new({
        "type"  => JSON::Any.new("tool_use"),
        "id"    => JSON::Any.new(tool_call.id),
        "name"  => JSON::Any.new(tool_call.function.name),
        "input" => input,
      })
    end

    # `is_error: true` (champ API) pour un outil en échec : le modèle sait
    # que `content` est une erreur à corriger, pas un résultat.
    private def tool_result_block(message : Core::ToolMessage) : JSON::Any
      block = {
        "type"        => JSON::Any.new("tool_result"),
        "tool_use_id" => JSON::Any.new(message.tool_call_id),
        "content"     => JSON::Any.new(message.content),
      }
      block["is_error"] = JSON::Any.new(true) if message.error?
      JSON::Any.new(block)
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
      if (tools = @bound_tools) && !tools.empty?
        # `tools` est TOUJOURS émis, y compris pour `ToolChoice.none`
        # (`{"type":"none"}`) : l'API exige leur définition dès que la
        # conversation contient des blocs `tool_use` / `tool_result`.
        payload["tools"] = JSON::Any.new(tools.map { |t| anthropic_tool_schema(t) })
        if choice = @tool_choice
          payload["tool_choice"] = anthropic_tool_choice(choice, tools)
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
          # Non atteint : le setter `response_format=` lève déjà à la
          # configuration (aucun équivalent Anthropic).
          raise ArgumentError.new(
            "L'API Anthropic n'a pas de JSON mode générique : utilisez ResponseFormat.json_schema")
        in .json_schema?
          schema = Core::JsonSchemaStrictifier.strictify(format.schema.not_nil!)
          payload["output_config"] = JSON::Any.new({
            "format" => JSON::Any.new({
              "type"   => JSON::Any.new("json_schema"),
              "schema" => schema,
            } of String => JSON::Any),
          } of String => JSON::Any)
        end
      end
      payload
    end

    # Format Anthropic : auto / any / tool, avec le champ optionnel
    # `disable_parallel_tool_use` (au plus un appel par tour). Valide au
    # passage qu'un outil forcé est bien lié (l'API répondrait sinon par
    # un 400 peu lisible).
    private def anthropic_tool_choice(choice : Core::ToolChoice, tools : Array(Core::Tool)) : JSON::Any
      hash = Hash(String, JSON::Any).new
      case choice.kind
      in .auto?
        hash["type"] = JSON::Any.new("auto")
      in .required?
        hash["type"] = JSON::Any.new("any")
      in .tool?
        name = choice.tool_name.not_nil!
        unless tools.any? { |tool| tool.name == name }
          raise ArgumentError.new(
            "tool_choice force l'outil '#{name}' mais il n'est pas lié (bind_tools)")
        end
        hash["type"] = JSON::Any.new("tool")
        hash["name"] = JSON::Any.new(name)
      in .none?
        hash["type"] = JSON::Any.new("none")
      end
      if choice.disable_parallel_tool_use
        hash["disable_parallel_tool_use"] = JSON::Any.new(true)
      end
      JSON::Any.new(hash)
    end

    # Convertit le schéma OpenAI (`{type, function: {name, description, parameters}}`)
    # vers le format Anthropic (`{name, description, input_schema}`). En mode
    # strict : drapeau `strict: true` AU NIVEAU DE L'OUTIL (exigence
    # anthropic-version 2026-10-21) et schéma en forme « à omission »
    # (required partiel, sans unions — forme des exemples officiels).
    private def anthropic_tool_schema(tool : Core::Tool) : JSON::Any
      hash = {
        "name"        => JSON::Any.new(tool.name),
        "description" => JSON::Any.new(tool.description),
      } of String => JSON::Any
      if tool.strict?
        hash["strict"] = JSON::Any.new(true)
        hash["input_schema"] = Core::JsonSchemaStrictifier.omission_form(tool.parameters_schema)
      else
        hash["input_schema"] = tool.parameters_schema
      end
      JSON::Any.new(hash)
    end

    private def headers : HTTP::Headers
      headers = HTTP::Headers.new
      headers["x-api-key"] = @api_key
      headers["anthropic-version"] = @api_version
      headers["Content-Type"] = "application/json"
      headers
    end

    # Un 401 avec une clé VIDE est presque toujours ANTHROPIC_API_KEY
    # oubliée — enrichir le message évite la confusion avec une clé révoquée.
    private def auth_hint : String
      if @api_key.empty?
        " — aucune clé d'API fournie : définissez ANTHROPIC_API_KEY ou passez api_key: à l'initialisation"
      else
        ""
      end
    end

    # --- Parsing des réponses ---

    # Défensif : un statut 2xx ne garantit pas un corps Anthropic valide
    # (proxys, passerelles, ...) — structure inattendue normalisée en
    # `Errors::MalformedResponseError` plutôt qu'en `KeyError` brut.
    private def parse_response(body : String) : Core::AIMessage
      begin
        data = JSON.parse(body)
      rescue ex : JSON::ParseException
        raise Errors::MalformedResponseError.new("Corps de réponse non JSON", body)
      end
      content_blocks = data["content"]?.try(&.as_a?)
      unless content_blocks
        raise Errors::MalformedResponseError.new("Réponse sans tableau content", body)
      end
      text_parts = [] of String
      tool_calls = [] of Core::ToolCall
      content_blocks.each do |block|
        case block["type"]?.try(&.as_s?)
        when "text"
          text_parts << (block["text"]?.try(&.as_s?) || "")
        when "tool_use"
          id = block["id"]?.try(&.as_s?)
          name = block["name"]?.try(&.as_s?)
          unless id && name
            raise Errors::MalformedResponseError.new("bloc tool_use sans id ou name", body)
          end
          tool_calls << Core::ToolCall.new(
            id: id,
            name: name,
            arguments: (block["input"]? || JSON::Any.new({} of String => JSON::Any)).to_json
          )
        end
      end
      usage = data["usage"]?.try do |u|
        next unless u.as_h?
        prompt = u["input_tokens"]?.try(&.as_i?) || 0
        completion = u["output_tokens"]?.try(&.as_i?) || 0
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
