# Scripted chat model for testing ReAct agents and reasoning loops.
class ScriptedChatModel < LangChain::Core::BaseChatModel
  property responses : Array(LangChain::Core::AIMessage)
  property calls = [] of Array(LangChain::Core::Message)
  property bound_tools_list = [] of LangChain::Core::Tool
  property bound_tool_choice : LangChain::Core::ToolChoice? = nil
  # tool_choice bound at EACH call (shared between copies, like `calls`).
  property call_tool_choices = [] of LangChain::Core::ToolChoice?
  # config received on each call (shared between copies).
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
    raise NotImplementedError.new("stream not supported")
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    # Also record on the original: the copy returned to the agent is not
    # directly observable from the spec.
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
