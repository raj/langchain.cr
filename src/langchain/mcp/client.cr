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
    # Tampon de lignes entre la fiber de lecture et les requêtes en attente.
    LINE_BUFFER = 64
    # Code JSON-RPC « méthode introuvable » (requêtes serveur non supportées).
    METHOD_NOT_FOUND = -32601

    @next_id = Atomic(Int64).new(0)
    @mutex = Mutex.new
    @process : Process?
    @lines : Channel(String?)?
    @eof = false
    @closed = false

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
    # en `Core::Tool` exploitables par un agent. Suit la pagination
    # (`nextCursor`) jusqu'à la dernière page.
    def list_tools : Array(Core::Tool)
      tools = [] of Core::Tool
      cursor = nil
      loop do
        params = Hash(String, JSON::Any).new
        params["cursor"] = JSON::Any.new(cursor) if cursor
        response = send_request("tools/list", JSON::Any.new(params))
        if err = response.error
          raise Errors::MCPError.new("Erreur MCP (#{err.code}): #{err.message}")
        end
        result = response.result || raise Errors::MCPError.new("Réponse MCP vide pour tools/list")

        tools_json = result["tools"]?.try(&.as_a?) ||
                     raise Errors::MCPError.new("Clé 'tools' absente de la réponse MCP")
        tools_json.each do |t_raw|
          defn = ToolDefinition.from_json(t_raw.to_json)
          tools << ToolAdapter.new(self, defn).as(Core::Tool)
        end

        cursor = result["nextCursor"]?.try(&.as_s?)
        break if cursor.nil? || cursor.empty?
      end
      tools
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
        content_msg = content_text(result) || result["content"]?.try(&.to_json) || "Échec de l'outil MCP"
        raise Errors::ToolExecutionError.new("Erreur d'exécution de l'outil MCP '#{name}' : #{content_msg}")
      end

      content_text(result) || result.to_json
    end

    # Ferme les flux et le processus sous-jacent s'il existe (attend sa
    # fin : pas de processus zombie). Sans verrou : une requête en attente
    # est débloquée par la fermeture du flux (`MCPError`) au lieu de bloquer
    # `close` indéfiniment.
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

    # Texte agrégé des blocs `content` de type texte (`nil` si aucun).
    private def content_text(result : JSON::Any) : String?
      content = result["content"]?.try(&.as_a?) || return
      texts = content.compact_map { |item| item["text"]?.try(&.as_s?) }
      texts.empty? ? nil : texts.join("\n")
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
      @mutex.synchronize { write_line(notification.to_json) }
    end

    # --- Transport JSON-RPC ---

    private def send_request(method : String, params : JSON::Any) : JSONRPCResponse
      raise Errors::MCPError.new("Client MCP fermé") if @closed
      id = @next_id.add(1) + 1
      request = JSONRPCRequest.new(id, method, params)

      @mutex.synchronize do
        write_line(request.to_json)
        await_response(id)
      end
    end

    # Écriture d'une ligne JSON-RPC (appelant : détient `@mutex`).
    private def write_line(json : String) : Nil
      @out_io.puts(json)
      @out_io.flush
    rescue ex : IO::Error
      raise Errors::MCPError.new("Écriture impossible vers le serveur MCP : #{ex.message}")
    end

    # Lit les messages jusqu'à la réponse portant l'identifiant ATTENDU.
    # Sans cet appariement, un serveur bavard décalerait toutes les
    # réponses d'un cran. Sont traités en chemin :
    # - lignes non-JSON parasites (bannières, logs sur stdout) : ignorées ;
    # - notifications serveur (`method` sans `id`) : ignorées ;
    # - REQUÊTES serveur (`method` + `id`, p.ex. `ping`) : répondues —
    #   jamais confondues avec la réponse attendue, même à id identique
    #   (les deux camps numérotent indépendamment) ;
    # - réponses tardives (requête précédente expirée) : ignorées.
    private def await_response(expected_id : Int64) : JSONRPCResponse
      loop do
        line = read_line
        message = begin
          JSON.parse(line)
        rescue JSON::ParseException
          Log.debug { "ligne MCP non-JSON ignorée : #{line.each_char.first(80).join}" }
          next
        end
        next unless message.as_h?

        if method = message["method"]?.try(&.as_s?)
          if raw_id = message["id"]?
            answer_server_request(raw_id, method)
          else
            Log.debug { "notification MCP ignorée : #{method}" }
          end
          next
        end

        if message["id"]?.try(&.as_i64?) == expected_id
          begin
            return JSONRPCResponse.from_json(line)
          rescue ex : JSON::ParseException
            raise Errors::MCPError.new("Réponse MCP malformée : #{ex.message}")
          end
        end
        Log.debug { "message MCP hors-séquence ignoré (id #{message["id"]?.inspect}, attendu #{expected_id})" }
      end
    end

    # Réponse aux requêtes initiées par le serveur : `ping` (keep-alive
    # exigé par la spec) ; toute autre méthode (`roots/list`,
    # `sampling/createMessage`... — capacités non annoncées au handshake)
    # reçoit « méthode introuvable » plutôt qu'un silence qui bloquerait le
    # serveur. L'id est renvoyé tel quel (entier OU chaîne).
    private def answer_server_request(raw_id : JSON::Any, method : String) : Nil
      reply = {"jsonrpc" => JSON::Any.new("2.0"), "id" => raw_id} of String => JSON::Any
      if method == "ping"
        reply["result"] = JSON::Any.new({} of String => JSON::Any)
      else
        reply["error"] = JSON::Any.new({
          "code"    => JSON::Any.new(METHOD_NOT_FOUND.to_i64),
          "message" => JSON::Any.new("Méthode non supportée par le client : #{method}"),
        } of String => JSON::Any)
      end
      write_line(reply.to_json)
    end

    # Lecture d'une ligne, bornée par le timeout.
    #
    # Une UNIQUE fiber lit `@in_io` pour toute la vie du client et pousse
    # les lignes dans un canal : après un timeout, la réponse tardive reste
    # dans le canal (puis est ignorée par appariement d'id) au lieu d'être
    # avalée par une fiber orpheline — le client reste synchronisé.
    private def read_line : String
      raise Errors::MCPError.new("Connexion MCP fermée inopinément") if @eof
      lines = (@lines ||= start_reader)
      line = if timeout = @timeout
               select
               when received = lines.receive
                 received
               when timeout(timeout)
                 raise Errors::MCPTimeoutError.new(
                   "Pas de réponse du serveur MCP après #{timeout.total_seconds}s")
               end
             else
               lines.receive
             end
      unless line
        @eof = true
        raise Errors::MCPError.new("Connexion MCP fermée inopinément")
      end
      line
    end

    # Fiber de lecture : une ligne par message ; `nil` signale la fin du
    # flux (EOF ou erreur d'E/S), après quoi la fiber s'arrête.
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
        # canal fermé : abandon propre
      end
      channel
    end
  end

  # Alias conforme à implementation.md §2.10
  alias MCPClient = Client
end
