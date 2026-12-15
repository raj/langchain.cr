module LangChain::Providers
  module OpenAICompatible
    # Authenticated "Bearer" transport for endpoints compatible with OpenAI
    # (OpenAI, DeepSeek, Groq, OpenRouter, vLLM, Ollama `/v1`, ...).
    class Client
      getter pool : ClientPool

      def initialize(base_url : URI, @api_key : String, **pool_options)
        @pool = ClientPool.new(base_url, **pool_options)
      end

      def post_json(path : String, body : String, timeout : Time::Span? = nil) : HTTP::Client::Response
        pool.post_json(path, body, headers, timeout: timeout)
      rescue ex : Errors::AuthenticationError
        raise Errors::AuthenticationError.new(ex.status_code, "#{ex.message}#{auth_hint}")
      end

      # Block passed via `yield` to allow forwarding of the providers'
      # `yield` through this layer.
      def post_stream(path : String, body : String, timeout : Time::Span? = nil,
                      & : HTTP::Client::Response -> T) forall T
        pool.post_stream(path, body, headers, timeout: timeout) { |response| yield response }
      rescue ex : Errors::AuthenticationError
        raise Errors::AuthenticationError.new(ex.status_code, "#{ex.message}#{auth_hint}")
      end

      private def headers : HTTP::Headers
        headers = HTTP::Headers.new
        headers["Authorization"] = "Bearer #{@api_key}"
        headers["Content-Type"] = "application/json"
        headers
      end

      # A 401 with an EMPTY key is almost always a forgotten environment
      # variable — enriching the message avoids confusion
      # with a revoked key.
      private def auth_hint : String
        if @api_key.empty?
          " — no API key provided: set OPENAI_API_KEY or pass api_key: at initialization"
        else
          ""
        end
      end
    end
  end
end
