module LangChain::Core
  # Tool registry shared by agents: registration by name,
  # typed execution (`ToolNotFoundError` / `ToolExecutionError` errors).
  class ToolRegistry
    getter tools = Hash(String, Tool).new

    # Registers a tool (returns self for chaining).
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

    # Executes a tool by name. Errors already typed by the library
    # (`Errors::...` — e.g. `ToolExecutionError` from a TypedTool, `MCPError`
    # from a remote tool) are re-raised as-is: they already carry
    # their context. Any other exception is normalized into
    # `Errors::ToolExecutionError`.
    def execute(name : String, arguments_json : String) : String
      self[name].call(arguments_json)
    rescue ex : Exception
      raise ex if ex.is_a?(Errors::Error)
      raise Errors::ToolExecutionError.new(
        "Tool '#{name}': #{ex.class} — #{ex.message}")
    end
  end
end
