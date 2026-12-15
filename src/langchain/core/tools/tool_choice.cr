module LangChain::Core
  # Tool calling policy passed to the model (`bind_tools`).
  #
  # | Variant     | OpenAI                          | Anthropic               |
  # |-------------|---------------------------------|-------------------------|
  # | `Auto`      | `"auto"` (API default)          | `{"type":"auto"}`       |
  # | `None`      | `"none"`                        | `{"type":"none"}` (tools kept) |
  # | `Required`  | `"required"`                    | `{"type":"any"}`        |
  # | `Tool(name)`| specific function forced        | `{"type":"tool","name"}`|
  #
  # The `disable_parallel_tool_use` flag bounds each turn to a SINGLE tool
  # call (OpenAI: top-level `"parallel_tool_calls": false`; Anthropic:
  # `disable_parallel_tool_use` field in the `tool_choice` object).
  #
  # ```
  # model.bind_tools(tools, ToolChoice.required)
  # model.bind_tools(tools, ToolChoice.tool("get_weather"))
  # # at most one tool call per turn:
  # model.bind_tools(tools, ToolChoice.auto(disable_parallel_tool_use: true))
  # ```
  #
  # NB: `None` on the Anthropic side has no API equivalent — the adapter
  # simply does not send the tools. Disabling parallelism
  # requires explicitly expressing the choice (`.auto(...)` is the spelling
  # for "default behavior + a single call").
  struct ToolChoice
    enum Kind
      Auto     # the model decides whether to call (default)
      None     # tool calls forbidden
      Required # at least one tool call required
      Tool     # a specific tool is forced
    end

    getter kind : Kind
    getter tool_name : String? # required if `Kind::Tool`
    getter disable_parallel_tool_use : Bool

    def initialize(@kind : Kind, @tool_name : String? = nil,
                   disable_parallel_tool_use : Bool = false)
      if @kind.tool? && @tool_name.nil?
        raise ArgumentError.new(
          "ToolChoice::Tool requires a tool name (ToolChoice.tool(\"name\"))"
        )
      end
      if @kind.tool? && (name = @tool_name) && name.empty?
        raise ArgumentError.new("ToolChoice::Tool requires a non-empty tool name")
      end
      if @kind.none? && disable_parallel_tool_use
        raise ArgumentError.new(
          "ToolChoice::None forbids any tool call: disable_parallel_tool_use is contradictory"
        )
      end
      @disable_parallel_tool_use = disable_parallel_tool_use
    end

    def self.auto(*, disable_parallel_tool_use : Bool = false) : self
      new(Kind::Auto, disable_parallel_tool_use: disable_parallel_tool_use)
    end

    def self.none : self
      new(Kind::None)
    end

    def self.required(*, disable_parallel_tool_use : Bool = false) : self
      new(Kind::Required, disable_parallel_tool_use: disable_parallel_tool_use)
    end

    def self.tool(name : String, *, disable_parallel_tool_use : Bool = false) : self
      new(Kind::Tool, name, disable_parallel_tool_use: disable_parallel_tool_use)
    end

    def auto? : Bool
      @kind.auto?
    end

    def none? : Bool
      @kind.none?
    end

    def required? : Bool
      @kind.required?
    end

    def tool? : Bool
      @kind.tool?
    end
  end
end
