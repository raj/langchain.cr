module LangChain::MCP
  # Adaptateur convertissant un outil MCP (`ToolDefinition`) en un `Core::Tool`
  # utilisable directement dans `ToolRegistry` ou `ToolCallingAgent`.
  class ToolAdapter < Core::Tool
    getter client : Client
    getter definition : ToolDefinition

    def initialize(@client : Client, @definition : ToolDefinition)
    end

    def name : String
      @definition.name
    end

    def description : String
      @definition.description || ""
    end

    def parameters_schema : JSON::Any
      @definition.input_schema
    end

    def call(args_json : String) : String
      parsed = JSON.parse(args_json)
      @client.call_tool(name, parsed)
    end
  end
end
