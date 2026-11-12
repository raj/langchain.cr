module LangChain::Providers
  module OpenAICompatible
    # Transport authentifié « Bearer » pour les endpoints compatibles OpenAI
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

      # Bloc transmis par `yield` pour autoriser le forwarding du `yield`
      # des providers à travers cette couche.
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

      # Un 401 avec une clé VIDE est presque toujours une variable
      # d'environnement oubliée — enrichir le message évite la confusion
      # avec une clé révoquée.
      private def auth_hint : String
        if @api_key.empty?
          " — aucune clé d'API fournie : définissez OPENAI_API_KEY ou passez api_key: à l'initialisation"
        else
          ""
        end
      end
    end
  end
end
