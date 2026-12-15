require "http/server"

# Local stub HTTP server for provider specs (cf. implementation.md
# Sprint 1: "local stub HTTP server (stdlib HTTP::Server) so as not to
# depend on a third-party shard at runtime").
#
# Counts connections (unique remote addresses) and requests, and
# captures the last request received for assertions.
class StubLLMServer
  getter request_count = 0
  property last_body : String = ""
  property last_authorization : String = ""
  property last_path : String = ""
  property last_headers : HTTP::Headers = HTTP::Headers.new
  # History of ALL request bodies (assertions on batches).
  getter bodies = [] of String

  @handler : HTTP::Server::Context -> Nil
  @connection_keys = Set(String).new
  @server : HTTP::Server?
  @port : Int32 = 0

  def initialize(&@handler : HTTP::Server::Context ->)
  end

  def start : self
    server = HTTP::Server.new do |context|
      track(context)
      @handler.call(context)
    end
    address = server.bind_tcp("127.0.0.1", 0)
    @server = server
    spawn do
      server.listen
    rescue ex
      # Ignore exception when server is closed during teardown
    end
    @port = address.port
    self
  end

  # Base URL (with optional prefix, e.g. "/v1").
  def base_url(prefix : String = "") : String
    "http://127.0.0.1:#{@port}#{prefix}"
  end

  def connection_count : Int32
    @connection_keys.size
  end

  def close : Nil
    @server.try &.close
  end

  private def track(context : HTTP::Server::Context) : Nil
    key = context.request.remote_address.to_s
    @connection_keys << key
    @request_count += 1
    @last_body = context.request.body.try(&.gets_to_end) || ""
    @bodies << @last_body
    @last_authorization = context.request.headers["Authorization"]? || ""
    @last_path = context.request.path
    @last_headers = context.request.headers.dup
  end
end

# Builds a non-streaming OpenAI completion response.
def openai_completion(content : String = "Hello!") : String
  {
    "choices" => [{"message" => {"role" => "assistant", "content" => content}}],
    "usage"   => {"prompt_tokens" => 10, "completion_tokens" => 5, "total_tokens" => 15},
  }.to_json
end

# Builds an OpenAI SSE event (chat completion delta).
def openai_sse_event(delta : Hash) : String
  "data: #{({"choices" => [{"delta" => delta}]}).to_json}\n\n"
end

# Builds an OpenAI completion response with tool_calls.
def openai_tool_completion : String
  {
    "choices" => [{
      "message" => {
        "role"       => "assistant",
        "content"    => "",
        "tool_calls" => [{
          "id"       => "call_1",
          "type"     => "function",
          "function" => {"name" => "weather", "arguments" => %q({"city": "Paris"})},
        }],
      },
    }],
    "usage" => {"prompt_tokens" => 9, "completion_tokens" => 4, "total_tokens" => 13},
  }.to_json
end

# Builds a non-streaming Anthropic response.
def anthropic_completion(content : String = "Hello!") : String
  {
    "content" => [{"type" => "text", "text" => content}],
    "usage"   => {"input_tokens" => 10, "output_tokens" => 5},
  }.to_json
end

# Builds an Anthropic SSE event.
def anthropic_sse_event(event : Hash) : String
  "data: #{event.to_json}\n\n"
end

# Shared dummy tool for testing schema injection.
module LangChain::Providers
  class EchoTool < Core::Tool
    def name : String
      "echo"
    end

    def description : String
      "Returns the argument as-is."
    end

    def parameters_schema : JSON::Any
      JSON.parse(%q({"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}))
    end

    def call(args_json : String) : String
      args_json
    end
  end
end
