module LangChain::MCP
  # Client Model Context Protocol (MCP) communiquant par JSON-RPC 2.0.
  # Permet d'intégrer des outils distants ou locaux (stdio / processus fils)
  # directement dans l'écosystème de langchain.cr.
  class Client
    @next_id = Atomic(Int64).new(0)
    @mutex = Mutex.new
    @process : Process?

    getter in_io : IO
    getter out_io : IO

    # Initialisation directe avec des flux IO (stdio, socket, mémoire, mock de test).
    def initialize(@in_io : IO, @out_io : IO, @process : Process? = nil)
    end

    # Démarre un serveur MCP en tant que processus fils via Stdio.
    def self.stdio(command : String, args : Array(String) = [] of String) : self
      process = Process.new(
        command,
        args,
        input: Process::Redirect::Pipe,
        output: Process::Redirect::Pipe,
        error: Process::Redirect::Inherit
      )
      new(process.output, process.input, process)
    end

    # Liste tous les outils déclarés par le serveur MCP et les enveloppe
    # en `Core::Tool` exploitables par un agent.
    def list_tools : Array(Core::Tool)
      response = send_request("tools/list", JSON::Any.new(Hash(String, JSON::Any).new))
      if err = response.error
        raise Errors::ToolExecutionError.new("Erreur MCP (#{err.code}): #{err.message}")
      end
      result = response.result || raise Errors::ToolExecutionError.new("Réponse MCP vide pour tools/list")

      tools_json = result["tools"]? || raise Errors::ToolExecutionError.new("Clé 'tools' absente de la réponse MCP")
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

    private def send_request(method : String, params : JSON::Any) : JSONRPCResponse
      id = @next_id.add(1)
      request = JSONRPCRequest.new(id, method, params)

      raw_response = @mutex.synchronize do
        @out_io.puts(request.to_json)
        @out_io.flush
        line = @in_io.gets
        line || raise Errors::ToolExecutionError.new("Connexion MCP fermée inopinément")
      end

      JSONRPCResponse.from_json(raw_response)
    end
  end

  # Alias conforme à implementation.md §2.10
  alias MCPClient = Client
end
