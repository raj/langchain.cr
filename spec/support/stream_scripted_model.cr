# Modèle scripté streemant des deltas (specs du streaming LCEL composé).
class StreamScriptedModel < LangChain::Core::BaseChatModel
  property deltas = ["Bon", "jour", " !"]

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

# Modèle dont le flux échoue APRÈS quelques deltas (erreur d'API en cours
# de streaming) — specs de la propagation d'erreur du protocole delta.
class FailingStreamModel < LangChain::Core::BaseChatModel
  def initialize(@deltas : Array(String) = [] of String)
  end

  def invoke(input : LangChain::Core::PromptValue,
             config : LangChain::Core::RunnableConfig? = nil) : LangChain::Core::AIMessage
    raise LangChain::Errors::AuthenticationError.new(401, "clé invalide")
  end

  def stream(messages : Array(LangChain::Core::Message), config : LangChain::Core::RunnableConfig? = nil,
             &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    @deltas.each { |delta| yield LangChain::Core::AIMessageChunk.new(delta) }
    raise LangChain::Errors::AuthenticationError.new(401, "clé invalide")
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    self
  end
end
