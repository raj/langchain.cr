module LangChain::Providers
  # Modèle d'embeddings pour tout endpoint compatible OpenAI (`POST {base_url}/embeddings`).
  # Couvre OpenAI, Ollama `/v1`, vLLM, et d'autres fournisseurs compatibles.
  class OpenAICompatibleEmbeddings < RAG::BaseEmbeddings
    property model : String
    property dimensions : Int32?

    getter base_url : String
    getter client : OpenAICompatible::Client
    # Revue : cf. OpenAICompatibleChatModel — getter seul.
    getter max_retries : Int32

    def initialize(
      @model : String = "text-embedding-3-small",
      @api_key : String = ENV.fetch("OPENAI_API_KEY", ""),
      @base_url : String = "https://api.openai.com/v1",
      @dimensions : Int32? = nil,
      @timeout : Time::Span = 60.seconds,
      @max_retries : Int32 = 3,
    )
      @client = OpenAICompatible::Client.new(
        URI.parse(@base_url),
        @api_key,
        max_retries: @max_retries,
        timeout: @timeout
      )
    end

    def embed_documents(texts : Array(String)) : Array(Array(Float64))
      return [] of Array(Float64) if texts.empty?

      body_hash = {
        "model" => JSON::Any.new(@model),
        "input" => JSON::Any.new(texts.map { |t| JSON::Any.new(t) }),
      } of String => JSON::Any

      if dims = @dimensions
        body_hash["dimensions"] = JSON::Any.new(dims.to_i64)
      end

      response = @client.post_json("/embeddings", body_hash.to_json)
      json = JSON.parse(response.body)

      items = json["data"].as_a.sort_by { |item| item["index"].as_i }
      items.map do |item|
        item["embedding"].as_a.map(&.as_f)
      end
    end

    def embed_query(text : String) : Array(Float64)
      res = embed_documents([text])
      res.first? || [] of Float64
    end
  end
end
