require "../spec_helper"

# Serveur factice JSON-RPC 2.0 pour les tests du client MCP.
# Conforme au protocole : répond au handshake `initialize`, ignore les
# notifications (messages sans id), et sait émettre du bruit parasite.
class MockMCPServer
  getter in_pipe : IO::FileDescriptor
  getter out_pipe : IO::FileDescriptor
  getter received_methods = [] of String

  @client_in : IO::FileDescriptor
  @client_out : IO::FileDescriptor
  @running = true

  # Modes perturbateurs pour tester la robustesse du transport :
  # - `chaotic` : intercale (avant chaque réponse tools/*) une ligne non-JSON,
  #   une notification serveur ET une réponse au mauvais id — le client doit
  #   tout ignorer et appairer sur le bon id.
  # - `swallow_tools_list` : ne répond jamais à tools/list (test du timeout).
  property chaotic = false
  property swallow_tools_list = false
  # - `server_requests` : avant la réponse à tools/list, le serveur émet un
  #   `ping` portant le MÊME id que la requête en cours, et un `roots/list`
  #   à id chaîne — le client doit y répondre sans les confondre.
  # - `delay_first_tools_list` : la 1re réponse à tools/list arrive après
  #   ce délai (test de resynchronisation après timeout).
  # - `paginate` : tools/list découpé en deux pages (`nextCursor`).
  property server_requests = false
  property delay_first_tools_list : Time::Span? = nil
  property paginate = false
  # Réponses du CLIENT aux requêtes serveur.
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
      # Arrêt normal du serveur factice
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

    # Réponse du client à une requête serveur.
    unless method
      @client_replies << req
      return
    end

    # Notification (sans id) : aucune réponse attendue.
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
      emit_noise if @chaotic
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

  # Bruit parasite typique d'un serveur bavard : log non-JSON sur stdout,
  # notification de logging, réponse tardive d'une autre requête.
  private def emit_noise : Nil
    emit_raw("== mock server log line ==")
    emit({"jsonrpc" => "2.0", "method" => "notifications/message",
          "params" => {"level" => "info", "data" => "bruit"}})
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
    it "effectue le handshake initialize/initialized au démarrage" do
      server = MockMCPServer.new
      client = server.client
      client.list_tools # garantit le séquencement des traitements serveur

      server.received_methods.first.should eq("initialize")
      server.received_methods.should contain("notifications/initialized")
      server.received_methods.should contain("tools/list")

      server.close
      client.close
    end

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

    it "ignore notifications, réponses hors-séquence et lignes parasites (appariement par id)" do
      server = MockMCPServer.new
      server.chaotic = true
      client = server.client

      tools = client.list_tools
      tools.size.should eq(2)

      result = client.call_tool("database_query", JSON.parse(%({"query": "SELECT 1"})))
      result.should eq("Résultat pour : SELECT 1")

      server.close
      client.close
    end

    it "lève MCPTimeoutError quand le serveur reste muet" do
      server = MockMCPServer.new
      server.swallow_tools_list = true
      client = server.client(timeout: 50.milliseconds)

      expect_raises(Errors::MCPTimeoutError, /Pas de réponse du serveur MCP/) do
        client.list_tools
      end

      server.close
      client.close
    end

    it "reste synchronisé après un timeout (réponse tardive ignorée, pas avalée)" do
      # Revue : la fiber de lecture orpheline consommait la ligne suivante —
      # la réponse de la requête suivante était perdue.
      server = MockMCPServer.new
      server.delay_first_tools_list = 150.milliseconds
      client = server.client(timeout: 100.milliseconds)

      expect_raises(Errors::MCPTimeoutError) { client.list_tools }
      # La réponse tardive (id expiré) arrive AVANT celle-ci : ignorée.
      client.call_tool("database_query", JSON.parse(%({"query": "SELECT 2"})))
        .should eq("Résultat pour : SELECT 2")

      server.close
      client.close
    end

    it "répond aux requêtes serveur (ping) sans les confondre avec la réponse attendue" do
      server = MockMCPServer.new
      server.server_requests = true
      client = server.client

      client.list_tools.size.should eq(2) # le ping au même id n'est pas pris pour la réponse

      # les réponses du client sont traitées en asynchrone par le mock
      50.times { break if server.client_replies.size >= 2; sleep 5.milliseconds }
      server.client_replies.size.should eq(2)
      ping, roots = server.client_replies
      ping["result"].as_h.should be_empty
      roots["id"].as_s.should eq("r1")
      roots["error"]["code"].as_i.should eq(-32601)

      server.close
      client.close
    end

    it "suit la pagination de tools/list (nextCursor)" do
      server = MockMCPServer.new
      server.paginate = true
      client = server.client

      client.list_tools.map(&.name).should eq(["page1_tool", "page2_tool"])

      server.close
      client.close
    end

    it "close débloque une requête en attente au lieu de la laisser pendre" do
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
      server.close # le serveur s'arrête : EOF côté client
      select
      when error = done.receive
        error.should be_a(Errors::MCPError)
      when timeout(1.second)
        fail "requête toujours bloquée après la fermeture"
      end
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
