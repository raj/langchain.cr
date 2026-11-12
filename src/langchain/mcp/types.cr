module LangChain::MCP
  # Définition d'un outil tel qu'exposé par un serveur MCP.
  struct ToolDefinition
    include JSON::Serializable

    getter name : String
    getter description : String?

    @[JSON::Field(key: "inputSchema")]
    getter input_schema : JSON::Any

    def initialize(@name : String, @description : String?, @input_schema : JSON::Any)
    end
  end

  # Requête JSON-RPC 2.0.
  struct JSONRPCRequest
    include JSON::Serializable

    getter jsonrpc : String = "2.0"
    getter id : Int64
    getter method : String
    getter params : JSON::Any?

    def initialize(@id : Int64, @method : String, @params : JSON::Any? = nil)
    end
  end

  # Notification JSON-RPC 2.0 (sans id — aucune réponse attendue).
  struct JSONRPCNotification
    include JSON::Serializable

    getter jsonrpc : String = "2.0"
    getter method : String

    def initialize(@method : String)
    end
  end

  # Erreur JSON-RPC 2.0.
  struct JSONRPCError
    include JSON::Serializable

    getter code : Int32
    getter message : String
    getter data : JSON::Any?

    def initialize(@code : Int32, @message : String, @data : JSON::Any? = nil)
    end
  end

  # Réponse JSON-RPC 2.0.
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
