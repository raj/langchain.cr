module LangChain::Core
  # Message de conversation, type de base polymorphe.
  #
  # Hiérarchie : `SystemMessage`, `HumanMessage`, `AIMessage` (porteur des
  # `tool_calls` et du `usage`), `ToolMessage` (résultat d'un outil).
  #
  # ## Relecture polymorphe
  # Le constructeur généré par `JSON::Serializable` ne peut pas instancier un
  # struct abstrait : utilisez `Message.parse(json)` pour un message unique ou
  # `Array(Message).from_json(json)` pour une conversation complète. Après
  # `parse`, le type statique est `Message` : downcaster via `.as(AIMessage)`
  # pour accéder à `tool_calls`.
  abstract struct Message
    include JSON::Serializable

    getter role : MessageRole
    getter content : String

    def initialize(@role : MessageRole, @content : String)
    end

    # Fabrique polymorphe : aiguille vers le sous-type selon le champ "role".
    # Nommée `parse` pour ne pas masquer le `from_json` précisément typé
    # (retournant `self`) que `JSON::Serializable` génère pour chaque sous-type.
    def self.parse(json : String) : Message
      from_pull(JSON::PullParser.new(json))
    end

    # Rend `Array(Message).from_json` fonctionnel (redéfinit le constructeur
    # par pull-parser, qui sinon tenterait d'allouer le struct abstrait).
    def self.new(pull : JSON::PullParser) : Message
      from_pull(pull)
    end

    private def self.from_pull(pull : JSON::PullParser) : Message
      raw = pull.read_raw
      # `as_h?` : un élément non objet (`"hello"`, `1`) lève ArgumentError
      # (typée) au lieu de l'Exception générique de `JSON::Any#[]?`.
      role = JSON.parse(raw).as_h?.try(&.["role"]?).try(&.as_s?)
      unless role
        raise ArgumentError.new("Message sans champ 'role' : #{raw.each_char.first(80).join}")
      end
      case role
      when "system"    then SystemMessage.from_json(raw)
      when "user"      then HumanMessage.from_json(raw)
      when "assistant" then AIMessage.from_json(raw)
      when "tool"      then ToolMessage.from_json(raw)
      else
        raise ArgumentError.new("Rôle de message inconnu : #{role}")
      end
    end
  end

  # Instruction système / garde-fou du conversationnel.
  struct SystemMessage < Message
    def initialize(content : String)
      super(MessageRole::System, content)
    end
  end

  # Message de l'utilisateur.
  struct HumanMessage < Message
    def initialize(content : String)
      super(MessageRole::User, content)
    end
  end

  # Réponse du modèle. Porte les appels d'outils demandés (`tool_calls`) et
  # la consommation de tokens (`usage`) — omis du JSON lorsqu'ils sont à `nil`.
  struct AIMessage < Message
    getter tool_calls : Array(ToolCall)?
    getter usage : TokenUsage?

    def initialize(content : String, @tool_calls : Array(ToolCall)? = nil, @usage : TokenUsage? = nil)
      super(MessageRole::Assistant, content)
    end

    def has_tool_calls? : Bool
      !@tool_calls.nil? && !@tool_calls.not_nil!.empty?
    end
  end

  # Fragment de réponse en streaming. Se consomme au fil de l'eau ou s'agrège
  # via `+` (concaténation du contenu et des fragments d'appels d'outils).
  #
  # `usage` n'est porté que par le fragment TERMINAL (contenu vide) émis par
  # `BaseChatModel#stream_channel` quand le fournisseur rapporte la
  # consommation : un consommateur du flux la récupère ainsi sans perdre
  # l'information de l'`AIMessage` final.
  struct AIMessageChunk
    getter delta_content : String
    getter tool_call_chunks : Array(ToolCallChunk)?
    getter usage : TokenUsage?

    def content : String
      @delta_content
    end

    def initialize(@delta_content : String, @tool_call_chunks : Array(ToolCallChunk)? = nil,
                   @usage : TokenUsage? = nil)
    end

    # Fusion de deux chunks (agrégation standard côté consommateur de streaming).
    # Les usages se cumulent (un seul fragment en porte normalement).
    def +(other : AIMessageChunk) : AIMessageChunk
      merged_tools = if a = @tool_call_chunks
                       if b = other.tool_call_chunks
                         a + b
                       else
                         a
                       end
                     else
                       other.tool_call_chunks
                     end
      merged_usage = if (u = @usage) && (v = other.usage)
                       u + v
                     else
                       @usage || other.usage
                     end
      AIMessageChunk.new(@delta_content + other.delta_content, merged_tools, merged_usage)
    end

    # Message complet équivalent à l'agrégat : contenu, appels d'outils
    # reconstitués à partir des fragments (fusion PAR INDEX : `id`/`name`
    # du premier fragment qui les porte, arguments concaténés — `"{}"` si
    # aucun) et `usage`. C'est ce que retournerait `invoke` : un maillon aval
    # d'une chaîne streamée voit les mêmes `tool_calls`.
    def to_message : AIMessage
      AIMessage.new(@delta_content, merged_tool_calls, @usage)
    end

    private def merged_tool_calls : Array(ToolCall)?
      chunks = @tool_call_chunks
      return nil if chunks.nil? || chunks.empty?
      ids = Hash(Int32, String).new
      names = Hash(Int32, String).new
      args = Hash(Int32, String::Builder).new
      chunks.each do |chunk|
        if id = chunk.id
          ids[chunk.index] ||= id
        end
        if name = chunk.name
          names[chunk.index] ||= name
        end
        builder = (args[chunk.index] ||= String::Builder.new)
        if delta = chunk.arguments_delta
          builder << delta
        end
      end
      # Un appel sans id ni nom est inexploitable (flux tronqué) : ignoré.
      calls = args.keys.sort!.compact_map do |index|
        id = ids[index]?
        name = names[index]?
        next unless id && name
        arguments = args[index].to_s
        ToolCall.new(id, name, arguments.empty? ? "{}" : arguments)
      end
      calls.empty? ? nil : calls
    end
  end

  # Résultat d'un appel d'outil, renvoyé au modèle.
  #
  # `status` (cf. `status` de LangChain.py) : `Error` quand `content` est le
  # message d'erreur d'un outil en échec (`ToolCallingAgent` avec
  # `handle_tool_errors`). Les adaptateurs le transmettent quand l'API le
  # supporte (Anthropic : `tool_result.is_error`) ; OpenAI n'a pas
  # d'équivalent — le contenu porte alors seul l'information.
  #
  # Sérialisation : `status` est toujours émis (`"success"` / `"error"`) ;
  # un JSON sans `status` se relit en `Success`.
  struct ToolMessage < Message
    enum Status
      Success
      Error
    end

    getter tool_call_id : String
    getter name : String?

    getter status : Status = Status::Success

    def initialize(content : String, @tool_call_id : String, @name : String? = nil,
                   @status : Status = Status::Success)
      super(MessageRole::Tool, content)
    end

    # L'outil a-t-il échoué (`content` = message d'erreur) ?
    def error? : Bool
      @status.error?
    end
  end
end
