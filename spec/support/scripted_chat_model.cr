# Modèle de chat scripté pour tester les agents ReAct et les boucles de raisonnement.
class ScriptedChatModel < LangChain::Core::BaseChatModel
  property responses : Array(LangChain::Core::AIMessage)
  property calls = [] of Array(LangChain::Core::Message)
  property bound_tools_list = [] of LangChain::Core::Tool
  property bound_tool_choice : LangChain::Core::ToolChoice? = nil
  # tool_choice lié au moment de CHAQUE appel (partagé entre copies, comme `calls`).
  property call_tool_choices = [] of LangChain::Core::ToolChoice?
  # config reçue à chaque appel (partagée entre copies).
  property call_configs = [] of LangChain::Core::RunnableConfig?

  def initialize(@responses : Array(LangChain::Core::AIMessage) = [] of LangChain::Core::AIMessage)
  end

  def invoke(input : LangChain::Core::PromptValue, config : LangChain::Core::RunnableConfig? = nil) : LangChain::Core::AIMessage
    @calls << input.to_messages
    @call_tool_choices << @bound_tool_choice
    @call_configs << config
    @responses.shift? || LangChain::Core::AIMessage.new("Default response")
  end

  def stream(messages : Array(LangChain::Core::Message), config : LangChain::Core::RunnableConfig? = nil, &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    raise NotImplementedError.new("stream non supporté")
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    # Trace aussi côté original : la copie retournée à l'agent n'est pas
    # directement observable depuis la spec.
    @bound_tools_list = tools
    @bound_tool_choice = tool_choice
    copy = ScriptedChatModel.new(@responses)
    copy.calls = @calls
    copy.call_tool_choices = @call_tool_choices
    copy.call_configs = @call_configs
    copy.bound_tools_list = tools
    copy.bound_tool_choice = tool_choice
    copy
  end
end
