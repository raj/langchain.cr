require "log"

module LangChain::MCP
  # Model Context Protocol (MCP) client communicating via JSON-RPC 2.0.
  # Integrates remote or local tools (stdio / child processes)
  # directly into the langchain.cr ecosystem.
  #
  # Protocol compliance:
  # - the `initialize` → `notifications/initialized` handshake is performed at
  #   construction (MCP servers refuse requests before it);
  # - responses are matched by request identifier: server
  #   notifications (logs, progress) and late responses are ignored;
  # - each read is bounded by a timeout (`MCPTimeoutError`).
  class Client
    Log = ::Log.for("langchain.cr.mcp")

    # Protocol version requested at the handshake (the most widely supported).
    PROTOCOL_VERSION = "2024-11-05"
    DEFAULT_TIMEOUT  = 60.seconds
    # Line buffer between the reading fiber and pending requests.
    LINE_BUFFER = 64
    # JSON-RPC "method not found" code (unsupported server requests).
    METHOD_NOT_FOUND = -32601

    @next_id = Atomic(Int64).new(0)
    @mutex = Mutex.new
    @process : Process?
    @lines : Channel(String?)?
    @eof = false
    @closed = false

    # Client's INCOMING stream (server's standard output) — reading.
    getter in_io : IO
    # Client's OUTGOING stream (server's standard input) — writing.
    getter out_io : IO

    # Direct initialization with IO streams (stdio, socket, memory, test mock).
    #
    # `handshake : false` skips the initialization exchange (test servers
    # or already-initialized connections).
    def initialize(@in_io : IO, @out_io : IO, @process : Process? = nil,
                   @timeout : Time::Span? = DEFAULT_TIMEOUT, handshake : Bool = true)
      perform_handshake if handshake
    end

    # Starts an MCP server as a child process via Stdio.
    def self.stdio(command : String, args : Array(String) = [] of String,
                   timeout : Time::Span? = DEFAULT_TIMEOUT) : self
      process = Process.new(
        command,
        args,
        input: Process::Redirect::Pipe,
        output: Process::Redirect::Pipe,
        error: Process::Redirect::Inherit
      )
      new(process.output, process.input, process, timeout: timeout)
    end

    # Lists all tools declared by the MCP server and wraps them
    # as `Core::Tool`s usable by an agent. Follows pagination
    # (`nextCursor`) up to the last page.
    def list_tools : Array(Core::Tool)
      tools = [] of Core::Tool
      cursor = nil
      loop do
        params = Hash(String, JSON::Any).new
        params["cursor"] = JSON::Any.new(cursor) if cursor
        response = send_request("tools/list", JSON::Any.new(params))
        if err = response.error
          raise Errors::MCPError.new("MCP error (#{err.code}): #{err.message}")
        end
        result = response.result || raise Errors::MCPError.new("Empty MCP response for tools/list")

        tools_json = result["tools"]?.try(&.as_a?) ||
                     raise Errors::MCPError.new("Missing 'tools' key in MCP response")
        tools_json.each do |t_raw|
          defn = ToolDefinition.from_json(t_raw.to_json)
          tools << ToolAdapter.new(self, defn).as(Core::Tool)
        end

        cursor = result["nextCursor"]?.try(&.as_s?)
        break if cursor.nil? || cursor.empty?
      end
      tools
    end

    # Invokes a specific tool on the MCP server.
    def call_tool(name : String, arguments : JSON::Any) : String
      params = JSON::Any.new({
        "name"      => JSON::Any.new(name),
        "arguments" => arguments,
      })

      response = send_request("tools/call", params)

      if err = response.error
        raise Errors::ToolExecutionError.new("MCP error (#{err.code}): #{err.message}")
      end

      result = response.result || raise Errors::ToolExecutionError.new("Empty MCP response for tools/call")

      if result["isError"]?.try(&.as_bool?)
        content_msg = content_text(result) || result["content"]?.try(&.to_json) || "MCP tool failure"
        raise Errors::ToolExecutionError.new("Error executing MCP tool '#{name}': #{content_msg}")
      end

      content_text(result) || result.to_json
    end

    # Closes the streams and the underlying process if any (waits for its
    # end: no zombie process). Without a lock: a pending request
    # is unblocked by closing the stream (`MCPError`) instead of blocking
    # `close` indefinitely.
    def close : Nil
      return if @closed
      @closed = true
      @out_io.flush rescue nil
      @in_io.close rescue nil
      @out_io.close rescue nil
      if process = @process
        process.terminate rescue nil
        process.wait rescue nil
      end
    end

    # Aggregated text of `content` blocks of text type (`nil` if none).
    private def content_text(result : JSON::Any) : String?
      content = result["content"]?.try(&.as_a?) || return
      texts = content.compact_map { |item| item["text"]?.try(&.as_s?) }
      texts.empty? ? nil : texts.join("\n")
    end

    # --- MCP handshake ---

    # The protocol REQUIRES the initialize exchange before any request: the
    # server announces its capabilities, the client notifies the end of init.
    # (most servers reject `tools/list` without it).
    private def perform_handshake : Nil
      params = JSON::Any.new({
        "protocolVersion" => JSON::Any.new(PROTOCOL_VERSION),
        "capabilities"    => JSON::Any.new({} of String => JSON::Any),
        "clientInfo"      => JSON::Any.new({
          "name"    => JSON::Any.new("langchain.cr"),
          "version" => JSON::Any.new(LangChain::VERSION),
        }),
      })
      response = send_request("initialize", params)
      if err = response.error
        raise Errors::MCPError.new("MCP handshake failed (#{err.code}): #{err.message}")
      end

      notification = JSONRPCNotification.new("notifications/initialized")
      @mutex.synchronize { write_line(notification.to_json) }
    end

    # --- JSON-RPC transport ---

    private def send_request(method : String, params : JSON::Any) : JSONRPCResponse
      raise Errors::MCPError.new("MCP client closed") if @closed
      id = @next_id.add(1) + 1
      request = JSONRPCRequest.new(id, method, params)

      @mutex.synchronize do
        write_line(request.to_json)
        await_response(id)
      end
    end

    # Writing of a JSON-RPC line (caller: holds `@mutex`).
    private def write_line(json : String) : Nil
      @out_io.puts(json)
      @out_io.flush
    rescue ex : IO::Error
      raise Errors::MCPError.new("Unable to write to MCP server: #{ex.message}")
    end

    # Reads messages until the response bearing the EXPECTED identifier.
    # Without this matching, a chatty server would shift all
    # responses by one. Handled along the way:
    # - stray non-JSON lines (banners, logs on stdout): ignored;
    # - server notifications (`method` without `id`): ignored;
    # - server REQUESTS (`method` + `id`, e.g. `ping`): answered —
    #   never mistaken for the expected response, even with an identical id
    #   (both sides number independently);
    # - late responses (previous request expired): ignored.
    private def await_response(expected_id : Int64) : JSONRPCResponse
      loop do
        line = read_line
        message = begin
          JSON.parse(line)
        rescue JSON::ParseException
          Log.debug { "non-JSON MCP line ignored: #{line.each_char.first(80).join}" }
          next
        end
        next unless message.as_h?

        if method = message["method"]?.try(&.as_s?)
          if raw_id = message["id"]?
            answer_server_request(raw_id, method)
          else
            Log.debug { "ignored MCP notification: #{method}" }
          end
          next
        end

        if message["id"]?.try(&.as_i64?) == expected_id
          begin
            return JSONRPCResponse.from_json(line)
          rescue ex : JSON::ParseException
            raise Errors::MCPError.new("Malformed MCP response: #{ex.message}")
          end
        end
        Log.debug { "ignored out-of-sequence MCP message (id #{message["id"]?.inspect}, expected #{expected_id})" }
      end
    end

    # Response to server-initiated requests: `ping` (keep-alive
    # required by the spec); any other method (`roots/list`,
    # `sampling/createMessage`... — capabilities not announced at the handshake)
    # receives "method not found" rather than a silence that would block the
    # server. The id is returned as-is (integer OR string).
    private def answer_server_request(raw_id : JSON::Any, method : String) : Nil
      reply = {"jsonrpc" => JSON::Any.new("2.0"), "id" => raw_id} of String => JSON::Any
      if method == "ping"
        reply["result"] = JSON::Any.new({} of String => JSON::Any)
      else
        reply["error"] = JSON::Any.new({
          "code"    => JSON::Any.new(METHOD_NOT_FOUND.to_i64),
          "message" => JSON::Any.new("Method not supported by client: #{method}"),
        } of String => JSON::Any)
      end
      write_line(reply.to_json)
    end

    # Reading of a line, bounded by the timeout.
    #
    # A SINGLE fiber reads `@in_io` for the client's entire lifetime and pushes
    # lines into a channel: after a timeout, the late response stays
    # in the channel (then is ignored by id matching) instead of being
    # swallowed by an orphaned fiber — the client stays synchronized.
    private def read_line : String
      raise Errors::MCPError.new("MCP connection closed unexpectedly") if @eof
      lines = (@lines ||= start_reader)
      line = if timeout = @timeout
               select
               when received = lines.receive
                 received
               when timeout(timeout)
                 raise Errors::MCPTimeoutError.new(
                   "No response from MCP server after #{timeout.total_seconds}s")
               end
             else
               lines.receive
             end
      unless line
        @eof = true
        raise Errors::MCPError.new("MCP connection closed unexpectedly")
      end
      line
    end

    # Reading fiber: one line per message; `nil` signals the end of the
    # stream (EOF or I/O error), after which the fiber stops.
    private def start_reader : Channel(String?)
      channel = Channel(String?).new(LINE_BUFFER)
      spawn(name: "mcp-reader") do
        loop do
          line = begin
            @in_io.gets
          rescue IO::Error
            nil
          end
          channel.send(line)
          break if line.nil?
        end
      rescue Channel::ClosedError
        # closed channel: clean abandonment
      end
      channel
    end
  end

  # Alias compliant with implementation.md §2.10
  alias MCPClient = Client
end
