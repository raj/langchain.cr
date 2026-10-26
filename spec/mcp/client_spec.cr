require "../spec_helper"

# Serveur factice JSON-RPC 2.0 pour les tests du client MCP
class MockMCPServer
  getter in_pipe : IO::FileDescriptor
  getter out_pipe : IO::FileDescriptor

  @client_in : IO::FileDescriptor
  @client_out : IO::FileDescriptor
  @running = true

  def initialize
    @in_pipe, @client_out = IO.pipe
    @client_in, @out_pipe = IO.pipe

    spawn do
      while @running
        line = @in_pipe.gets
        break unless line
        handle_request(JSON.parse(line))
      end
    rescue ex
      # Arrêt normal du serveur factice
    end
  end

  def client : LangChain::MCP::Client
    LangChain::MCP::Client.new(@client_in, @client_out)
  end

  def close : Nil
    @running = false
    @in_pipe.close rescue nil
    @out_pipe.close rescue nil
  end

  private def handle_request(req : JSON::Any) : Nil
    id = req["id"].as_i64
    method = req["method"].as_s

    case method
    when "tools/list"
      reply(id, {
        "tools" => [
          {
            "name"        => "database_query",
            "description" => "Exécute une requête SQL en lecture seule",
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
            "description" => "Outil provoquant une erreur métier",
            "inputSchema" => {"type" => "object", "properties" => Hash(String, JSON::Any).new},
          },
        ],
      })
    when "tools/call"
      params = req["params"]
      tool_name = params["name"].as_s
      args = params["arguments"]

      if tool_name == "database_query"
        sql = args["query"].as_s
        reply(id, {
          "content" => [
            {"type" => "text", "text" => "Résultat pour : #{sql}"},
          ],
        })
      elsif tool_name == "fail_tool"
        reply(id, {
          "isError" => true,
          "content" => [
            {"type" => "text", "text" => "Permission refusée"},
          ],
        })
      else
        reply_error(id, -32601, "Méthode d'outil introuvable")
      end
    else
      reply_error(id, -32601, "Méthode inconnue : #{method}")
    end
  end

  private def reply(id : Int64, result : Hash) : Nil
    response = {
      "jsonrpc" => "2.0",
      "id"      => id,
      "result"  => result,
    }
    @out_pipe.puts(response.to_json)
    @out_pipe.flush
  end

  private def reply_error(id : Int64, code : Int32, message : String) : Nil
    response = {
      "jsonrpc" => "2.0",
      "id"      => id,
      "error"   => {
        "code"    => code,
        "message" => message,
      },
    }
    @out_pipe.puts(response.to_json)
    @out_pipe.flush
  end
end

module LangChain::MCP
  describe Client do
    it "liste les outils déclarés par le serveur MCP" do
      server = MockMCPServer.new
      client = server.client

      tools = client.list_tools
      tools.size.should eq(2)

      db_tool = tools.find { |t| t.name == "database_query" }.not_nil!
      db_tool.description.should eq("Exécute une requête SQL en lecture seule")
      db_tool.parameters_schema["properties"]["query"]["type"].as_s.should eq("string")

      server.close
      client.close
    end

    it "exécute un outil via tools/call" do
      server = MockMCPServer.new
      client = server.client

      tools = client.list_tools
      db_tool = tools.find { |t| t.name == "database_query" }.not_nil!

      result = db_tool.call(%({"query": "SELECT * FROM users"}))
      result.should eq("Résultat pour : SELECT * FROM users")

      server.close
      client.close
    end

    it "gère le drapeau isError d'un outil MCP en levant ToolExecutionError" do
      server = MockMCPServer.new
      client = server.client

      tools = client.list_tools
      fail_tool = tools.find { |t| t.name == "fail_tool" }.not_nil!

      expect_raises(Errors::ToolExecutionError, /Permission refusée/) do
        fail_tool.call("{}")
      end

      server.close
      client.close
    end

    it "s'intègre directement avec le ToolRegistry de langchain.cr" do
      server = MockMCPServer.new
      client = server.client

      registry = Core::ToolRegistry.new
      client.list_tools.each { |t| registry.register(t) }

      registry.has_tool?("database_query").should be_true
      res = registry.execute("database_query", %({"query": "COUNT(*)"}))
      res.should eq("Résultat pour : COUNT(*)")

      server.close
      client.close
    end
  end
end
