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

    # Exécute un outil par nom ; toute erreur est normalisée en
    # `Errors::ToolExecutionError` (sauf `ToolNotFoundError`).
    # Les `ToolExecutionError` existantes sont relancées telles quelles —
    # elles portent déjà le contexte (évite la double mention du nom).
    def execute(name : String, arguments_json : String) : String
      tool = self[name]
      tool.call(arguments_json)
    rescue ex : Errors::ToolNotFoundError | Errors::ToolExecutionError
      raise ex
    rescue ex : Exception
      raise Errors::ToolExecutionError.new(
        "Outil '#{name}' : #{ex.class} — #{ex.message}")
    end
  end
end
