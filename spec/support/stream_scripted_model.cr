# Modèle scripté streemant des deltas (specs du streaming LCEL composé).
class StreamScriptedModel < LangChain::Core::BaseChatModel
  property deltas = ["Bon", "jour", " !"]

  def invoke(input : LangChain::Core::PromptValue,
             config : LangChain::Core::RunnableConfig? = nil) : LangChain::Core::AIMessage
    LangChain::Core::AIMessage.new(@deltas.join)
  end

  def stream(messages : Array(LangChain::Core::Message),
             &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    @deltas.each { |delta| yield LangChain::Core::AIMessageChunk.new(delta) }
    LangChain::Core::AIMessage.new(@deltas.join)
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    self
  end
end
