require "log"

module LangChain::MCP
  # Client Model Context Protocol (MCP) communiquant par JSON-RPC 2.0.
  # Permet d'intégrer des outils distants ou locaux (stdio / processus fils)
  # directement dans l'écosystème de langchain.cr.
  #
  # Conformité protocolaire :
  # - le handshake `initialize` → `notifications/initialized` est effectué à
  #   la construction (les serveurs MCP refusent les requêtes avant) ;
  # - les réponses sont appariées par identifiant de requête : notifications
  #   serveur (logs, progression) et réponses tardives sont ignorées ;
  # - chaque lecture est bornée par un timeout (`MCPTimeoutError`).
  class Client
    Log = ::Log.for("langchain.cr.mcp")

    # Version du protocole demandée au handshake (la plus largement supportée).
    PROTOCOL_VERSION = "2024-11-05"
    DEFAULT_TIMEOUT  = 60.seconds

    @next_id = Atomic(Int64).new(0)
    @mutex = Mutex.new
    @process : Process?

    # Flux ENTRANT du client (sortie standard du serveur) — lecture.
    getter in_io : IO
    # Flux SORTANT du client (entrée standard du serveur) — écriture.
    getter out_io : IO

    # Initialisation directe avec des flux IO (stdio, socket, mémoire, mock de test).
    #
    # `handshake : false` saute l'échange d'initialisation (serveurs de test
    # ou connexions déjà initialisées).
    def initialize(@in_io : IO, @out_io : IO, @process : Process? = nil,
                   @timeout : Time::Span? = DEFAULT_TIMEOUT, handshake : Bool = true)
      perform_handshake if handshake
    end

    # Démarre un serveur MCP en tant que processus fils via Stdio.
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

    # Liste tous les outils déclarés par le serveur MCP et les enveloppe
    # en `Core::Tool` exploitables par un agent.
    def list_tools : Array(Core::Tool)
      response = send_request("tools/list", JSON::Any.new(Hash(String, JSON::Any).new))
      if err = response.error
        raise Errors::MCPError.new("Erreur MCP (#{err.code}): #{err.message}")
      end
      result = response.result || raise Errors::MCPError.new("Réponse MCP vide pour tools/list")

      tools_json = result["tools"]? || raise Errors::MCPError.new("Clé 'tools' absente de la réponse MCP")
      tools_json.as_a.map do |t_raw|
        defn = ToolDefinition.from_json(t_raw.to_json)
        ToolAdapter.new(self, defn).as(Core::Tool)
      end
    end

    # Invoque un outil spécifique sur le serveur MCP.
    def call_tool(name : String, arguments : JSON::Any) : String
      params = JSON::Any.new({
        "name"      => JSON::Any.new(name),
        "arguments" => arguments,
      })

      response = send_request("tools/call", params)

      if err = response.error
        raise Errors::ToolExecutionError.new("Erreur MCP (#{err.code}): #{err.message}")
      end

      result = response.result || raise Errors::ToolExecutionError.new("Réponse MCP vide pour tools/call")

      if result["isError"]?.try(&.as_bool?)
        content_msg = result["content"]?.try(&.to_s) || "Échec de l'outil MCP"
        raise Errors::ToolExecutionError.new("Erreur d'exécution de l'outil MCP '#{name}' : #{content_msg}")
      end

      if content = result["content"]?.try(&.as_a?)
        texts = content.compact_map do |item|
          item["text"]?.try(&.as_s?)
        end
        return texts.join("\n") unless texts.empty?
      end

      result.to_s
    end

    # Ferme les flux et le processus sous-jacent s'il existe.
    def close : Nil
      @mutex.synchronize do
        @out_io.flush rescue nil
        @in_io.close rescue nil
        @out_io.close rescue nil
        @process.try(&.terminate) rescue nil
      end
    end

    # --- Handshake MCP ---

    # Le protocole EXIGE l'échange initialize avant toute requête : le
    # serveur annonce ses capacités, le client notifie la fin d'init.
    # (la plupart des serveurs rejettent `tools/list` sans cela).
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
        raise Errors::MCPError.new("Handshake MCP échoué (#{err.code}): #{err.message}")
      end

      notification = JSONRPCNotification.new("notifications/initialized")
      @mutex.synchronize do
        @out_io.puts(notification.to_json)
        @out_io.flush
      end
    end

    # --- Transport JSON-RPC ---

    private def send_request(method : String, params : JSON::Any) : JSONRPCResponse
      id = @next_id.add(1)
      request = JSONRPCRequest.new(id, method, params)

      @mutex.synchronize do
        @out_io.puts(request.to_json)
        @out_io.flush
        await_response(id)
      end
    end

    # Lit les lignes jusqu'à la réponse portant l'identifiant ATTENDU.
    # Sans cet appariement, un serveur bavard (notifications de logs,
    # progression, réponses tardives d'autres requêtes) décalerait toutes
    # les réponses d'un cran. Les lignes non-JSON parasites (bannières,
    # logs sur stdout) sont ignorées de même.
    private def await_response(expected_id : Int64) : JSONRPCResponse
      loop do
        line = read_line
        begin
          response = JSONRPCResponse.from_json(line)
        rescue ex : JSON::ParseException
          Log.debug { "ligne MCP non-JSON ignorée : #{line.each_char.first(80).join}" }
          next
        end
        return response if response.id == expected_id
        Log.debug { "message MCP hors-séquence ignoré (id #{response.id.inspect}, attendu #{expected_id})" }
      end
    end

    # Lecture d'une ligne bornée par le timeout — un serveur muet ne doit
    # pas bloquer la fiber indéfiniment.
    #
    # NB : `select` sur `gets` exige un IO concret (le type statique ici est
    # l'union `IO+`) — la lecture part donc dans une fiber dédiée vers un
    # canal bufferisé de 1 (la fiber se termine toujours proprement, même
    # si le timeout a déjà fermé le canal).
    private def read_line : String
      timeout = @timeout
      return simple_read_line if timeout.nil?

      channel = Channel(String?).new(1)
      spawn do
        line = begin
          @in_io.gets
        rescue ex : IO::Error
          nil
        end
        channel.send(line) rescue nil # canal fermé après timeout : abandon propre
      end

      select
      when line = channel.receive
        line || raise Errors::MCPError.new("Connexion MCP fermée inopinément")
      when timeout(timeout)
        channel.close
        raise Errors::MCPTimeoutError.new(
          "Pas de réponse du serveur MCP après #{timeout.total_seconds}s")
      end
    end

    private def simple_read_line : String
      line = @in_io.gets
      line || raise Errors::MCPError.new("Connexion MCP fermée inopinément")
    end
  end

  # Alias conforme à implementation.md §2.10
  alias MCPClient = Client
end
