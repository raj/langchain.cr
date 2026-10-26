module LangChain::Core
  # Gabarit de conversation combinant des messages paramétrés par rôle.
  #
  # Le rôle `Tool` n'est pas un gabarit : il lève explicitement — les
  # `ToolMessage` s'ajoutent directement aux messages.
  class ChatPromptTemplate
    include Runnable(Hash(String, String), PromptValue)

    alias MessageTemplate = Tuple(MessageRole, String)

    getter message_templates : Array(MessageTemplate)

    def initialize(@message_templates : Array(MessageTemplate))
    end

    def self.from_messages(templates : Array(Tuple(MessageRole, String))) : self
      new(templates)
    end

    def input_variables : Set(String)
      vars = Set(String).new
      @message_templates.each do |_, tmpl|
        PromptTemplate.new(tmpl).input_variables.each { |v| vars << v }
      end
      vars
    end

    def invoke(input : Hash(String, String), config : RunnableConfig? = nil) : ChatPromptValue
      messages = @message_templates.map do |role, tmpl|
        pt = PromptTemplate.new(tmpl)
        rendered = pt.format(input)
        case role
        when MessageRole::System    then SystemMessage.new(rendered).as(Message)
        when MessageRole::User      then HumanMessage.new(rendered).as(Message)
        when MessageRole::Assistant then AIMessage.new(rendered).as(Message)
        when MessageRole::Tool
          raise ArgumentError.new(
            "Le rôle Tool n'est pas un gabarit : ajoutez des ToolMessage directement aux messages"
          )
        else
          HumanMessage.new(rendered).as(Message)
        end
      end
      ChatPromptValue.new(messages)
    end
  end
end
