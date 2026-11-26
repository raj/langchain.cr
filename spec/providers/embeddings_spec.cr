require "../spec_helper"
require "./support/stub_server"

# Helper pour fabriquer une réponse OpenAI embeddings valide
def openai_embeddings_response(embeddings : Array(Array(Float64))) : String
  data = embeddings.map_with_index do |vec, i|
    {
      "object"    => "embedding",
      "embedding" => vec,
      "index"     => i,
    }
  end

  {
    "object" => "list",
    "data"   => data,
    "model"  => "text-embedding-3-small",
    "usage"  => {"prompt_tokens" => 8, "total_tokens" => 8},
  }.to_json
end

module LangChain::Providers
  describe OpenAICompatibleEmbeddings do
    it "vectorise des documents et préserve l'ordre" do
      server = StubLLMServer.new do |context|
        context.response.print openai_embeddings_response([[0.1, 0.2], [0.3, 0.4]])
      end.start

      embeddings = OpenAICompatibleEmbeddings.new(
        "text-embedding-3-small",
        api_key: "secret",
        base_url: server.base_url
      )

      vectors = embeddings.embed_documents(["premier", "deuxième"])
      vectors.size.should eq(2)
      vectors[0].should eq([0.1, 0.2])
      vectors[1].should eq([0.3, 0.4])

      server.last_path.should eq("/embeddings")
      server.last_authorization.should eq("Bearer secret")

      payload = JSON.parse(server.last_body)
      payload["model"].as_s.should eq("text-embedding-3-small")
      payload["input"].as_a.map(&.as_s).should eq(["premier", "deuxième"])

      server.close
    end

    it "vectorise une requête unitaire via embed_query" do
      server = StubLLMServer.new do |context|
        context.response.print openai_embeddings_response([[0.5, 0.6, 0.7]])
      end.start

      embeddings = OpenAIEmbeddings.new(
        api_key: "key",
        base_url: server.base_url
      )

      vec = embeddings.embed_query("requête")
      vec.should eq([0.5, 0.6, 0.7])
      server.close
    end

    it "transmet le paramètre dimensions si configuré" do
      server = StubLLMServer.new do |context|
        context.response.print openai_embeddings_response([[0.1]])
      end.start

      embeddings = OpenAIEmbeddings.new(
        api_key: "key",
        base_url: server.base_url,
        dimensions: 256
      )

      embeddings.embed_query("test")
      payload = JSON.parse(server.last_body)
      payload["dimensions"].as_i.should eq(256)
      server.close
    end

    it "accepte des composantes entières (JSON 0 / 1)" do
      server = StubLLMServer.new do |context|
        context.response.print %({"data": [{"index": 0, "embedding": [0, 1, 0.5]}]})
      end.start

      embeddings = OpenAICompatibleEmbeddings.new(api_key: "t", base_url: server.base_url)
      embeddings.embed_query("x").should eq([0.0, 1.0, 0.5])
      server.close
    end

    it "lève MalformedResponseError sur une réponse inattendue" do
      server = StubLLMServer.new do |context|
        context.response.print "<html>proxy</html>"
      end.start

      embeddings = OpenAICompatibleEmbeddings.new(api_key: "t", base_url: server.base_url)
      expect_raises(Errors::MalformedResponseError, /non JSON/) { embeddings.embed_query("x") }
      server.close
    end

    it "lève MalformedResponseError si le nombre de vecteurs ne correspond pas" do
      server = StubLLMServer.new do |context|
        context.response.print openai_embeddings_response([[0.1]])
      end.start

      embeddings = OpenAICompatibleEmbeddings.new(api_key: "t", base_url: server.base_url)
      expect_raises(Errors::MalformedResponseError, /1 embedding\(s\) reçu\(s\) pour 2/) do
        embeddings.embed_documents(["a", "b"])
      end
      server.close
    end

    it "OpenAIEmbeddings / OllamaEmbeddings transmettent max_retries et batch_size" do
      OpenAIEmbeddings.new(api_key: "t", max_retries: 1, batch_size: 16).batch_size.should eq(16)
      ollama = OllamaEmbeddings.new(max_retries: 0, batch_size: 8)
      ollama.max_retries.should eq(0)
      ollama.batch_size.should eq(8)
    end

    it "gère une liste vide sans appel réseau" do
      server = StubLLMServer.new do |context|
        context.response.status_code = 500
      end.start

      embeddings = OpenAICompatibleEmbeddings.new("model", api_key: "k", base_url: server.base_url)
      embeddings.embed_documents([] of String).should be_empty
      server.request_count.should eq(0)
      server.close
    end

    it "découpe automatiquement les grandes listes en lots de batch_size" do
      # Le corps de requête est consommé par le stub avant le handler :
      # la réponse est taillée d'après le n° d'appel (100, 100, 50), et les
      # tailles RÉELLES des lots sont vérifiées via `server.bodies`.
      call_count = 0
      server = StubLLMServer.new do |context|
        call_count += 1
        count = call_count == 3 ? 50 : 100 # 3e lot = reste
        offset = (call_count - 1) * 100    # position globale du lot
        context.response.print openai_embeddings_response((offset...offset + count).map { |i| [i.to_f64] })
      end.start

      embeddings = OpenAICompatibleEmbeddings.new(
        "model", api_key: "k", base_url: server.base_url, batch_size: 100
      )
      vectors = embeddings.embed_documents((0..249).map(&.to_s)) # 250 → 3 lots

      vectors.size.should eq(250)
      vectors.map(&.first).should eq((0..249).map { |i| i.to_f64 }) # ordre global préservé
      server.bodies.map { |b| JSON.parse(b)["input"].as_a.size }.should eq([100, 100, 50])
      server.close
    end

    it "supporte OllamaEmbeddings avec base_url par défaut" do
      ollama = OllamaEmbeddings.new("nomic-embed-text")
      ollama.model.should eq("nomic-embed-text")
      ollama.base_url.should eq("http://localhost:11434/v1")
    end
  end

  describe "base_url avec chemin" do
    it "préfixe /embeddings du chemin de base_url" do
      server = StubLLMServer.new do |context|
        context.response.print openai_embeddings_response([[0.1]])
      end.start

      embeddings = OpenAICompatibleEmbeddings.new("m", api_key: "t", base_url: server.base_url("/v1"))
      embeddings.embed_query("x")
      server.last_path.should eq("/v1/embeddings")
      server.close
    end
  end
end
