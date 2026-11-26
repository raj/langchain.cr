module LangChain::Core
  # Emplacement réservé à une LISTE de messages dans un `ChatPromptTemplate`
  # (cf. `MessagesPlaceholder` de LangChain.py) — typiquement l'historique
  # d'une conversation, inséré entre le message système et la question.
  #
  # `optional: true` : rendu vide si aucune source n'est fournie (sinon
  # `ArgumentError`).
  struct MessagesPlaceholder
    getter variable_name : String
    getter? optional : Bool

    def initialize(@variable_name : String, @optional : Bool = false)
    end
  end

  # Gabarit de conversation combinant des messages paramétrés par rôle et
  # des emplacements de messages (`MessagesPlaceholder`).
  #
  # ```
  # prompt = ChatPromptTemplate.from_messages([
  #   {MessageRole::System, "Tu es {role}."},
  #   MessagesPlaceholder.new("history"),
  #   {MessageRole::User, "{question}"},
  # ])
  # # Source liée (contrat LCEL inchangé : l'entrée reste Hash(String, String)) :
  # chain = prompt.with_history("history", memory) | model
  # # ou fournie à l'appel :
  # prompt.format_messages({"role" => "...", "question" => "..."},
  #   {"history" => messages})
  # ```
  #
  # Le rôle `Tool` n'est pas un gabarit : il lève explicitement — les
  # `ToolMessage` s'ajoutent directement aux messages (ou via un placeholder).
  class ChatPromptTemplate
    include Runnable(Hash(String, String), PromptValue)

    alias MessageTemplate = Tuple(MessageRole, String)
    alias Entry = MessageTemplate | MessagesPlaceholder

    getter entries : Array(Entry)
    # Sources de messages liées aux placeholders (`with_messages`).
    @sources = Hash(String, Proc(Array(Message))).new
    # Gabarits pré-compilés (une analyse par construction, pas par appel).
    @compiled : Array(Tuple(MessageRole, PromptTemplate) | MessagesPlaceholder)

    def initialize(entries : Array(Entry))
      @entries = entries
      @compiled = entries.map do |entry|
        case entry
        in MessageTemplate     then {entry[0], PromptTemplate.new(entry[1])}.as(Tuple(MessageRole, PromptTemplate) | MessagesPlaceholder)
        in MessagesPlaceholder then entry.as(Tuple(MessageRole, PromptTemplate) | MessagesPlaceholder)
        end
      end
    end

    def self.new(templates : Array(MessageTemplate)) : self
      new(templates.map(&.as(Entry)))
    end

    def self.from_messages(templates : Array(MessageTemplate)) : self
      new(templates)
    end

    def self.from_messages(entries : Array(Entry)) : self
      new(entries)
    end

    # Gabarits de messages seuls (hors placeholders).
    def message_templates : Array(MessageTemplate)
      @entries.compact_map(&.as?(MessageTemplate))
    end

    # Variables texte attendues dans l'entrée `Hash(String, String)`.
    def input_variables : Set(String)
      vars = Set(String).new
      @compiled.each do |entry|
        if entry.is_a?(Tuple)
          entry[1].input_variables.each { |v| vars << v }
        end
      end
      vars
    end

    # Noms des placeholders de messages.
    def message_variables : Array(String)
      @entries.compact_map(&.as?(MessagesPlaceholder).try(&.variable_name))
    end

    # Copie liée : le placeholder `name` est rempli à CHAQUE rendu par le
    # bloc (évalué paresseusement — p.ex. l'état courant d'une mémoire).
    def with_messages(name : String, &block : -> Array(Message)) : self
      unless message_variables.includes?(name)
        raise ArgumentError.new("Aucun MessagesPlaceholder nommé '#{name}'")
      end
      copy = ChatPromptTemplate.new(@entries)
      copy.sources = @sources.merge({name => block})
      copy
    end

    # Copie liée à un historique de conversation (`Memory::BaseChatHistory`) :
    # ses messages courants sont insérés à chaque rendu.
    def with_history(name : String, history : ::LangChain::Memory::BaseChatHistory) : self
      with_messages(name) { history.messages }
    end

    protected def sources=(@sources : Hash(String, Proc(Array(Message))))
    end

    # Rend la conversation. `messages` fournit (ou remplace) le contenu des
    # placeholders pour cet appel ; à défaut, la source liée est utilisée.
    def format_messages(values : Hash(String, String),
                        messages : Hash(String, Array(Message)) = {} of String => Array(Message)) : Array(Message)
      result = [] of Message
      @compiled.each do |entry|
        case entry
        in MessagesPlaceholder
          result.concat(placeholder_messages(entry, messages))
        in Tuple(MessageRole, PromptTemplate)
          result << render(entry[0], entry[1].format(values))
        end
      end
      result
    end

    def invoke(input : Hash(String, String), config : RunnableConfig? = nil) : ChatPromptValue
      ChatPromptValue.new(format_messages(input))
    end

    private def placeholder_messages(placeholder : MessagesPlaceholder,
                                     provided : Hash(String, Array(Message))) : Array(Message)
      name = placeholder.variable_name
      if msgs = provided[name]?
        msgs
      elsif source = @sources[name]?
        source.call
      elsif placeholder.optional?
        [] of Message
      else
        raise ArgumentError.new(
          "Placeholder de messages '#{name}' sans source : liez-la (with_messages / with_history) " \
          "ou passez-la à format_messages, ou déclarez-le optional")
      end
    end

    private def render(role : MessageRole, text : String) : Message
      case role
      in MessageRole::System    then SystemMessage.new(text)
      in MessageRole::User      then HumanMessage.new(text)
      in MessageRole::Assistant then AIMessage.new(text)
      in MessageRole::Tool
        raise ArgumentError.new(
          "Le rôle Tool n'est pas un gabarit : ajoutez des ToolMessage directement aux messages"
        )
      end
    end
  end
end
