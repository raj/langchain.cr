module LangChain::Providers
  # Modèle d'embeddings pour tout endpoint compatible OpenAI (`POST {base_url}/embeddings`).
  # Couvre OpenAI, Ollama `/v1`, vLLM, et d'autres fournisseurs compatibles.
  class OpenAICompatibleEmbeddings < RAG::BaseEmbeddings
    # Les APIs limitent le nombre d'inputs par requête (OpenAI : 2048) —
    # `embed_documents` découpe automatiquement en lots de `batch_size`.
    DEFAULT_BATCH_SIZE = 128

    property model : String
    property dimensions : Int32?
    property batch_size : Int32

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
      @batch_size : Int32 = DEFAULT_BATCH_SIZE,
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
      texts.each_slice(@batch_size).flat_map { |batch| embed_batch(batch) }.to_a
    end

    def embed_query(text : String) : Array(Float64)
      res = embed_documents([text])
      res.first? || [] of Float64
    end

    private def embed_batch(batch : Array(String)) : Array(Array(Float64))
      body_hash = {
        "model" => JSON::Any.new(@model),
        "input" => JSON::Any.new(batch.map { |t| JSON::Any.new(t) }),
      } of String => JSON::Any

      if dims = @dimensions
        body_hash["dimensions"] = JSON::Any.new(dims.to_i64)
      end

      response = @client.post_json("/embeddings", body_hash.to_json)
      parse_embeddings(response.body, batch.size)
    end

    # Défensif (cf. `OpenAICompatibleChatModel#parse_chat_response`) : toute
    # structure inattendue → `Errors::MalformedResponseError`. Les
    # composantes entières (`0`, `1`) sont acceptées comme flottants.
    private def parse_embeddings(body : String, expected : Int32) : Array(Array(Float64))
      json = begin
        JSON.parse(body)
      rescue JSON::ParseException
        raise Errors::MalformedResponseError.new("Corps de réponse non JSON", body)
      end
      items = json["data"]?.try(&.as_a?) ||
              raise Errors::MalformedResponseError.new("Réponse sans tableau data", body)
      vectors = items.map_with_index do |item, position|
        index = item["index"]?.try(&.as_i?) || position
        raw = item["embedding"]?.try(&.as_a?) ||
              raise Errors::MalformedResponseError.new("Élément sans embedding", body)
        vector = raw.map do |value|
          value.as_f? || value.as_i64?.try(&.to_f64) ||
            raise Errors::MalformedResponseError.new("Composante d'embedding non numérique", body)
        end
        {index, vector}
      end
      if vectors.size != expected
        raise Errors::MalformedResponseError.new(
          "#{vectors.size} embedding(s) reçu(s) pour #{expected} texte(s)", body)
      end
      vectors.sort_by(&.[0]).map(&.[1])
    end
  end
end
