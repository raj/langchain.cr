# Error hierarchy of `langchain.cr` (cf. implementation.md §4.2).
module LangChain::Errors
  class Error < Exception; end

  # Error returned by an LLM provider (non-2xx HTTP status).
  class APIError < Error
    getter status_code : Int32

    def initialize(@status_code : Int32, message : String)
      super("API Error (#{@status_code}): #{message}")
    end
  end

  # 401/403 — invalid or missing API key.
  class AuthenticationError < APIError; end

  # 429 — quota exceeded or rate limit reached.
  class RateLimitError < APIError; end

  # Requested tool not found in the `ToolRegistry`.
  class ToolNotFoundError < Error; end

  # Tool execution failed.
  class ToolExecutionError < Error; end

  # The model output could not be parsed.
  class OutputParserError < Error; end

  # The agent exceeded its maximum number of iterations.
  class AgentMaxIterationsError < Error; end

  # Persistence failure — unreadable history file (corrupted) or
  # unwritable (cf. Memory::FileChatHistory).
  class PersistenceError < Error; end

  # Unreadable provider response: 2xx status but unexpected body
  # (e.g. a proxy intercepting the request and returning HTML).
  class MalformedResponseError < Error
    getter body : String

    def initialize(reason : String, @body : String)
      super("#{reason} — body: #{snippet(@body)}")
    end

    # UTF-8-safe truncation (cutting at a byte could break a character).
    private def snippet(body : String) : String
      body = body.each_char.first(200).join
      body.size == 200 ? "#{body}…" : body
    end
  end

  # Maximum socket read/write timeout exceeded (`RunnableConfig#timeout`).
  class TimeoutError < Error; end

  # MCP protocol failure (handshake, malformed JSON-RPC transport, ...).
  class MCPError < Error; end

  # The MCP server did not respond within the required time.
  class MCPTimeoutError < MCPError; end
end
