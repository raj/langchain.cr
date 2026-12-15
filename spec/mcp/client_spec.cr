require "../spec_helper"

# Mock JSON-RPC 2.0 server for MCP client tests.
# Protocol-compliant: answers the `initialize` handshake, ignores
# notifications (messages without an id), and can emit stray noise.
class MockMCPServer
  getter in_pipe : IO::FileDescriptor
  getter out_pipe : IO::FileDescriptor
  getter received_methods = [] of String

  @client_in : IO::FileDescriptor
  @client_out : IO::FileDescriptor
  @running = true

  # Disruptive modes for testing transport robustness:
  # - `chaotic`: interleaves (before each tools/* response) a non-JSON line,
  #   a server notification AND a response with the wrong id — the client must
  #   ignore everything and match on the right id.
  # - `swallow_tools_list`: never answers tools/list (timeout test).
  property chaotic = false
  property swallow_tools_list = false
  # - `server_requests`: before the response to tools/list, the server emits a
  #   `ping` carrying the SAME id as the in-flight request, and a `roots/list`
  #   with a string id — the client must answer them without confusing them.
  # - `delay_first_tools_list`: the 1st response to tools/list arrives after
  #   this delay (post-timeout resynchronization test).
  # - `paginate`: tools/list split into two pages (`nextCursor`).
  property server_requests = false
  property delay_first_tools_list : Time::Span? = nil
  property paginate = false
  # The CLIENT's replies to server requests.
  getter client_replies = [] of JSON::Any
  @tools_list_count = 0

  def initialize
    @in_pipe, @client_out = IO.pipe
    @client_in, @out_pipe = IO.pipe

    spawn do
      while @running
        line = @in_pipe.gets
        break unless line
        handle_line(line)
      end
    rescue ex
      # Normal shutdown of the mock server
    end
  end

  def client(timeout : Time::Span? = LangChain::MCP::Client::DEFAULT_TIMEOUT) : LangChain::MCP::Client
    LangChain::MCP::Client.new(@client_in, @client_out, timeout: timeout)
  end

  def close : Nil
    @running = false
    @in_pipe.close rescue nil
    @out_pipe.close rescue nil
  end

  private def handle_line(line : String) : Nil
    req = JSON.parse(line)
    method = req["method"]?.try(&.as_s?)
    @received_methods << method if method

    # The client's response to a server request.
    unless method
      @client_replies << req
      return
    end

    # Notification (without id): no response expected.
    return if method && req["id"]?.nil?

    id = req["id"].as_i64
    case method
    when "initialize"
      reply(id, {
        "protocolVersion" => LangChain::MCP::Client::PROTOCOL_VERSION,
        "capabilities"    => {} of String => JSON::Any,
        "serverInfo"      => {"name" => "mock-mcp", "version" => "0.0.0"},
      })
    when "tools/list"
      return if @swallow_tools_list
      @tools_list_count += 1
      if (delay = @delay_first_tools_list) && @tools_list_count == 1
        sleep delay
      end
      emit_noise if @chaotic
      if @server_requests
        emit({"jsonrpc" => "2.0", "id" => id, "method" => "ping"})
        emit({"jsonrpc" => "2.0", "id" => "r1", "method" => "roots/list"})
      end
      if @paginate
        cursor = req["params"]?.try(&.["cursor"]?).try(&.as_s?)
        if cursor.nil?
          reply(id, {"tools"      => [{"name" => "page1_tool", "inputSchema" => {"type" => "object"}}],
                     "nextCursor" => "p2"})
        else
          reply(id, {"tools" => [{"name" => "page2_tool", "inputSchema" => {"type" => "object"}}]})
        end
        return
      end
      reply(id, {
        "tools" => [
          {
            "name"        => "database_query",
            "description" => "Executes a read-only SQL query",
            "inputSchema" => {
              "type"       => "object",
              "properties" => {
                "query" => {"type" => "string"},
              },
              "required" => ["query"],
            },
          },
          {
            "name"        => "fail_tool",
            "description" => "Tool that triggers a business error",
            "inputSchema" => {"type" => "object", "properties" => Hash(String, JSON::Any).new},
          },
        ],
      })
    when "tools/call"
      emit_noise if @chaotic
      params = req["params"]
      tool_name = params["name"].as_s
      args = params["arguments"]

      if tool_name == "database_query"
        sql = args["query"].as_s
        reply(id, {
          "content" => [
            {"type" => "text", "text" => "Result for: #{sql}"},
          ],
        })
      elsif tool_name == "fail_tool"
        reply(id, {
          "isError" => true,
          "content" => [
            {"type" => "text", "text" => "Permission denied"},
          ],
        })
      else
        reply_error(id, -32601, "Tool method not found")
      end
    else
      reply_error(id, -32601, "Unknown method: #{method}")
    end
  end

  # Typical stray noise from a chatty server: non-JSON log on stdout,
  # logging notification, late response to another request.
  private def emit_noise : Nil
    emit_raw("== mock server log line ==")
    emit({"jsonrpc" => "2.0", "method" => "notifications/message",
          "params" => {"level" => "info", "data" => "noise"}})
    emit({"jsonrpc" => "2.0", "id" => 999_999_i64, "result" => {} of String => JSON::Any})
  end

  private def reply(id : Int64, result : Hash) : Nil
    emit({"jsonrpc" => "2.0", "id" => id, "result" => result})
  end

  private def reply_error(id : Int64, code : Int32, message : String) : Nil
    emit({"jsonrpc" => "2.0", "id" => id,
          "error" => {"code" => code, "message" => message}})
  end

  private def emit(msg : Hash) : Nil
    @out_pipe.puts(msg.to_json)
    @out_pipe.flush
  end

  private def emit_raw(line : String) : Nil
    @out_pipe.puts(line)
    @out_pipe.flush
  end
end

module LangChain::MCP
  describe Client do
    it "performs the initialize/initialized handshake at startup" do
      server = MockMCPServer.new
      client = server.client
      client.list_tools # guarantees server-side processing order

      server.received_methods.first.should eq("initialize")
      server.received_methods.should contain("notifications/initialized")
      server.received_methods.should contain("tools/list")

      server.close
      client.close
    end

    it "lists the tools declared by the MCP server" do
      server = MockMCPServer.new
      client = server.client

      tools = client.list_tools
      tools.size.should eq(2)

      db_tool = tools.find { |t| t.name == "database_query" }.not_nil!
      db_tool.description.should eq("Executes a read-only SQL query")
      db_tool.parameters_schema["properties"]["query"]["type"].as_s.should eq("string")

      server.close
      client.close
    end

    it "ignores notifications, out-of-order responses and stray lines (matching by id)" do
      server = MockMCPServer.new
      server.chaotic = true
      client = server.client

      tools = client.list_tools
      tools.size.should eq(2)

      result = client.call_tool("database_query", JSON.parse(%({"query": "SELECT 1"})))
      result.should eq("Result for: SELECT 1")

      server.close
      client.close
    end

    it "raises MCPTimeoutError when the server stays silent" do
      server = MockMCPServer.new
      server.swallow_tools_list = true
      client = server.client(timeout: 50.milliseconds)

      expect_raises(Errors::MCPTimeoutError, /No response from MCP server/) do
        client.list_tools
      end

      server.close
      client.close
    end

    it "stays synchronized after a timeout (late response ignored, not swallowed)" do
      # Review: the orphaned reader fiber consumed the next line —
      # the next request's response was lost.
      server = MockMCPServer.new
      server.delay_first_tools_list = 150.milliseconds
      client = server.client(timeout: 100.milliseconds)

      expect_raises(Errors::MCPTimeoutError) { client.list_tools }
      # The late response (expired id) arrives BEFORE this one: ignored.
      client.call_tool("database_query", JSON.parse(%({"query": "SELECT 2"})))
        .should eq("Result for: SELECT 2")

      server.close
      client.close
    end

    it "answers server requests (ping) without confusing them with the expected response" do
      server = MockMCPServer.new
      server.server_requests = true
      client = server.client

      client.list_tools.size.should eq(2) # the ping with the same id is not taken for the response

      # client replies are processed asynchronously by the mock
      50.times { break if server.client_replies.size >= 2; sleep 5.milliseconds }
      server.client_replies.size.should eq(2)
      ping, roots = server.client_replies
      ping["result"].as_h.should be_empty
      roots["id"].as_s.should eq("r1")
      roots["error"]["code"].as_i.should eq(-32601)

      server.close
      client.close
    end

    it "follows tools/list pagination (nextCursor)" do
      server = MockMCPServer.new
      server.paginate = true
      client = server.client

      client.list_tools.map(&.name).should eq(["page1_tool", "page2_tool"])

      server.close
      client.close
    end

    it "close unblocks a pending request instead of leaving it hanging" do
      server = MockMCPServer.new
      server.swallow_tools_list = true
      client = server.client(timeout: nil)

      done = Channel(Exception?).new(1)
      spawn do
        client.list_tools
        done.send(nil)
      rescue ex
        done.send(ex)
      end
      sleep 20.milliseconds
      server.close # the server stops: EOF on the client side
      select
      when error = done.receive
        error.should be_a(Errors::MCPError)
      when timeout(1.second)
        fail "request still blocked after close"
      end
      client.close
    end

    it "executes a tool via tools/call" do
      server = MockMCPServer.new
      client = server.client

      tools = client.list_tools
      db_tool = tools.find { |t| t.name == "database_query" }.not_nil!

      result = db_tool.call(%({"query": "SELECT * FROM users"}))
      result.should eq("Result for: SELECT * FROM users")

      server.close
      client.close
    end

    it "handles an MCP tool's isError flag by raising ToolExecutionError" do
      server = MockMCPServer.new
      client = server.client

      tools = client.list_tools
      fail_tool = tools.find { |t| t.name == "fail_tool" }.not_nil!

      expect_raises(Errors::ToolExecutionError, /Permission denied/) do
        fail_tool.call("{}")
      end

      server.close
      client.close
    end

    it "integrates directly with langchain.cr's ToolRegistry" do
      server = MockMCPServer.new
      client = server.client

      registry = Core::ToolRegistry.new
      client.list_tools.each { |t| registry.register(t) }

      registry.has_tool?("database_query").should be_true
      res = registry.execute("database_query", %({"query": "COUNT(*)"}))
      res.should eq("Result for: COUNT(*)")

      server.close
      client.close
    end
  end
end
