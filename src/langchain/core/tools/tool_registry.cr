module LangChain::Core
  # Registre d'outils partagé par les agents : enregistrement par nom,
  # exécution typée (erreurs `ToolNotFoundError` / `ToolExecutionError`).
  class ToolRegistry
    getter tools = Hash(String, Tool).new

    # Enregistre un outil (retourne self pour chaîner).
    def register(tool : Tool) : self
      @tools[tool.name] = tool
      self
    end

    def [](name : String) : Tool
      @tools.fetch(name) { raise Errors::ToolNotFoundError.new("Tool not found: #{name}") }
    end

    def has_tool?(name : String) : Bool
      @tools.has_key?(name)
    end

    def values : Array(Tool)
      @tools.values
    end

    def size : Int32
      @tools.size
    end

    # Exécute un outil par nom. Les erreurs déjà typées de la bibliothèque
    # (`Errors::...` — p.ex. `ToolExecutionError` d'un TypedTool, `MCPError`
    # d'un outil distant) sont relancées telles quelles : elles portent déjà
    # leur contexte. Toute autre exception est normalisée en
    # `Errors::ToolExecutionError`.
    def execute(name : String, arguments_json : String) : String
      self[name].call(arguments_json)
    rescue ex : Exception
      raise ex if ex.is_a?(Errors::Error)
      raise Errors::ToolExecutionError.new(
        "Outil '#{name}' : #{ex.class} — #{ex.message}")
    end
  end
end
