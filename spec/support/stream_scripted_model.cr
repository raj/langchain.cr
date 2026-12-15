# Scripted model streaming deltas (composed LCEL streaming specs).
class StreamScriptedModel < LangChain::Core::BaseChatModel
  property deltas = ["Hel", "lo", " !"]

  def invoke(input : LangChain::Core::PromptValue,
             config : LangChain::Core::RunnableConfig? = nil) : LangChain::Core::AIMessage
    LangChain::Core::AIMessage.new(@deltas.join)
  end

  def stream(messages : Array(LangChain::Core::Message), config : LangChain::Core::RunnableConfig? = nil,
             &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    @deltas.each { |delta| yield LangChain::Core::AIMessageChunk.new(delta) }
    LangChain::Core::AIMessage.new(@deltas.join)
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    self
  end
end

# Model whose stream fails AFTER a few deltas (API error mid-stream)
# — specs for delta protocol error propagation.
class FailingStreamModel < LangChain::Core::BaseChatModel
  def initialize(@deltas : Array(String) = [] of String)
  end

  def invoke(input : LangChain::Core::PromptValue,
             config : LangChain::Core::RunnableConfig? = nil) : LangChain::Core::AIMessage
    raise LangChain::Errors::AuthenticationError.new(401, "invalid key")
  end

  def stream(messages : Array(LangChain::Core::Message), config : LangChain::Core::RunnableConfig? = nil,
             &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    @deltas.each { |delta| yield LangChain::Core::AIMessageChunk.new(delta) }
    raise LangChain::Errors::AuthenticationError.new(401, "invalid key")
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    self
  end
end
