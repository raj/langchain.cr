# Fake model conforming to the LCEL contract (Input = PromptValue):
# returns the prompt text as-is. Shared by the specs.
class EchoModel < LangChain::Core::BaseChatModel
  def invoke(input : LangChain::Core::PromptValue, config : LangChain::Core::RunnableConfig? = nil) : LangChain::Core::AIMessage
    LangChain::Core::AIMessage.new(input.to_string)
  end

  def stream(messages : Array(LangChain::Core::Message), config : LangChain::Core::RunnableConfig? = nil, &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    raise NotImplementedError.new("stream not supported by EchoModel")
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    self
  end
end
