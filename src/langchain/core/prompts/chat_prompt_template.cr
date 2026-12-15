module LangChain::Core
  # Placeholder for a LIST of messages in a `ChatPromptTemplate`
  # (cf. `MessagesPlaceholder` of LangChain.py) — typically the history
  # of a conversation, inserted between the system message and the question.
  #
  # `optional: true`: rendered empty if no source is provided (otherwise
  # `ArgumentError`).
  struct MessagesPlaceholder
    getter variable_name : String
    getter? optional : Bool

    def initialize(@variable_name : String, @optional : Bool = false)
    end
  end

  # Conversation template combining role-parameterized messages and
  # message placeholders (`MessagesPlaceholder`).
  #
  # ```
  # prompt = ChatPromptTemplate.from_messages([
  #   {MessageRole::System, "You are {role}."},
  #   MessagesPlaceholder.new("history"),
  #   {MessageRole::User, "{question}"},
  # ])
  # # Bound source (unchanged LCEL contract: the input remains Hash(String, String)):
  # chain = prompt.with_history("history", memory) | model
  # # or provided at call time:
  # prompt.format_messages({"role" => "...", "question" => "..."},
  #   {"history" => messages})
  # ```
  #
  # The `Tool` role is not a template: it explicitly raises — `ToolMessage`s
  # are added directly to the messages (or via a placeholder).
  class ChatPromptTemplate
    include Runnable(Hash(String, String), PromptValue)

    alias MessageTemplate = Tuple(MessageRole, String)
    alias Entry = MessageTemplate | MessagesPlaceholder

    getter entries : Array(Entry)
    # Message sources bound to placeholders (`with_messages`).
    @sources = Hash(String, Proc(Array(Message))).new
    # Pre-compiled templates (one parse per construction, not per call).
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

    # Message templates only (excluding placeholders).
    def message_templates : Array(MessageTemplate)
      @entries.compact_map(&.as?(MessageTemplate))
    end

    # Text variables expected in the `Hash(String, String)` input.
    def input_variables : Set(String)
      vars = Set(String).new
      @compiled.each do |entry|
        if entry.is_a?(Tuple)
          entry[1].input_variables.each { |v| vars << v }
        end
      end
      vars
    end

    # Names of the message placeholders.
    def message_variables : Array(String)
      @entries.compact_map(&.as?(MessagesPlaceholder).try(&.variable_name))
    end

    # Bound copy: the `name` placeholder is filled on EACH render by the
    # block (evaluated lazily — e.g. the current state of a memory).
    def with_messages(name : String, &block : -> Array(Message)) : self
      unless message_variables.includes?(name)
        raise ArgumentError.new("No MessagesPlaceholder named '#{name}'")
      end
      copy = ChatPromptTemplate.new(@entries)
      copy.sources = @sources.merge({name => block})
      copy
    end

    # Copy bound to a conversation history (`Memory::BaseChatHistory`):
    # its current messages are inserted on each render.
    def with_history(name : String, history : ::LangChain::Memory::BaseChatHistory) : self
      with_messages(name) { history.messages }
    end

    protected def sources=(@sources : Hash(String, Proc(Array(Message))))
    end

    # Renders the conversation. `messages` provides (or replaces) the content of
    # placeholders for this call; failing that, the bound source is used.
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
          "Messages placeholder '#{name}' without a source: bind it (with_messages / with_history), " \
          "pass it to format_messages, or declare it optional")
      end
    end

    private def render(role : MessageRole, text : String) : Message
      case role
      in MessageRole::System    then SystemMessage.new(text)
      in MessageRole::User      then HumanMessage.new(text)
      in MessageRole::Assistant then AIMessage.new(text)
      in MessageRole::Tool
        raise ArgumentError.new(
          "The Tool role is not a template: add ToolMessages directly to the messages"
        )
      end
    end
  end
end
