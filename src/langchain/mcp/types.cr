module LangChain::MCP
  # Definition of a tool as exposed by an MCP server.
  struct ToolDefinition
    include JSON::Serializable

    getter name : String
    getter description : String?

    @[JSON::Field(key: "inputSchema")]
    getter input_schema : JSON::Any

    def initialize(@name : String, @description : String?, @input_schema : JSON::Any)
    end
  end

  # JSON-RPC 2.0 request.
  struct JSONRPCRequest
    include JSON::Serializable

    getter jsonrpc : String = "2.0"
    getter id : Int64
    getter method : String
    getter params : JSON::Any?

    def initialize(@id : Int64, @method : String, @params : JSON::Any? = nil)
    end
  end

  # JSON-RPC 2.0 notification (no id — no response expected).
  struct JSONRPCNotification
    include JSON::Serializable

    getter jsonrpc : String = "2.0"
    getter method : String

    def initialize(@method : String)
    end
  end

  # JSON-RPC 2.0 error.
  struct JSONRPCError
    include JSON::Serializable

    getter code : Int32
    getter message : String
    getter data : JSON::Any?

    def initialize(@code : Int32, @message : String, @data : JSON::Any? = nil)
    end
  end

  # JSON-RPC 2.0 response.
  struct JSONRPCResponse
    include JSON::Serializable

    getter jsonrpc : String = "2.0"
    getter id : Int64?
    getter result : JSON::Any?
    getter error : JSONRPCError?

    def initialize(@id : Int64?, @result : JSON::Any? = nil, @error : JSONRPCError? = nil)
    end
  end
end
