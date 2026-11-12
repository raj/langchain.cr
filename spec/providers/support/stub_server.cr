require "http/server"

# Serveur HTTP stub local pour les specs des providers (cf. implementation.md
# Sprint 1 : « serveur HTTP stub local (stdlib HTTP::Server) pour ne pas
# dépendre d'un shard tiers en runtime »).
#
# Compte les connexions (adresses distantes uniques) et les requêtes, et
# capture la dernière requête reçue pour les assertions.
class StubLLMServer
  getter request_count = 0
  property last_body : String = ""
  property last_authorization : String = ""
  property last_path : String = ""
  property last_headers : HTTP::Headers = HTTP::Headers.new
  # Historique de TOUS les corps de requête (assertions sur les lots).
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

  # URL de base (avec préfixe éventuel, ex. "/v1").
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

# Fabrique une réponse de completion OpenAI non streamante.
def openai_completion(content : String = "Salut !") : String
  {
    "choices" => [{"message" => {"role" => "assistant", "content" => content}}],
    "usage"   => {"prompt_tokens" => 10, "completion_tokens" => 5, "total_tokens" => 15},
  }.to_json
end

# Fabrique un événement SSE OpenAI (delta de chat completion).
def openai_sse_event(delta : Hash) : String
  "data: #{({"choices" => [{"delta" => delta}]}).to_json}\n\n"
end

# Fabrique une réponse de completion OpenAI avec tool_calls.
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

# Fabrique une réponse Anthropic non streamante.
def anthropic_completion(content : String = "Salut !") : String
  {
    "content" => [{"type" => "text", "text" => content}],
    "usage"   => {"input_tokens" => 10, "output_tokens" => 5},
  }.to_json
end

# Fabrique un événement SSE Anthropic.
def anthropic_sse_event(event : Hash) : String
  "data: #{event.to_json}\n\n"
end

# Outil factice partagé pour tester l'injection de schémas.
module LangChain::Providers
  class EchoTool < Core::Tool
    def name : String
      "echo"
    end

    def description : String
      "Renvoie l'argument tel quel."
    end

    def parameters_schema : JSON::Any
      JSON.parse(%q({"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}))
    end

    def call(args_json : String) : String
      args_json
    end
  end
end
