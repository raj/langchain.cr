require "../spec_helper"
require "../support/fake_embeddings"

# Compteur d'appels pour prouver qu'un pré-filtrage vide n'atteint
# jamais le modèle d'embeddings.
class CountingEmbeddings < FakeEmbeddings
  property query_calls = 0

  def embed_query(text : String) : Array(Float64)
    @query_calls += 1
    super
  end
end

module LangChain::RAG
  describe MathUtils do
    it "calcule 1.0 pour des vecteurs identiques" do
      vec = [1.0, 2.0, 3.0]
      MathUtils.cosine_similarity(vec, vec).should be_close(1.0, 1e-6)
    end

    it "calcule 0.0 pour des vecteurs orthogonaux" do
      a = [1.0, 0.0]
      b = [0.0, 1.0]
      MathUtils.cosine_similarity(a, b).should be_close(0.0, 1e-6)
    end

    it "calcule -1.0 pour des vecteurs opposés" do
      a = [1.0, 0.0]
      b = [-1.0, 0.0]
      MathUtils.cosine_similarity(a, b).should be_close(-1.0, 1e-6)
    end

    it "retourne 0.0 si l'un des vecteurs est le vecteur nul" do
      a = [0.0, 0.0]
      b = [1.0, 2.0]
      MathUtils.cosine_similarity(a, b).should eq(0.0)
    end

    it "lève ArgumentError en cas de dimensions différentes" do
      expect_raises(ArgumentError, /même dimension/) do
        MathUtils.cosine_similarity([1.0], [1.0, 2.0])
      end
    end
  end

  describe InMemoryVectorStore do
    it "ajoute des documents et retrouve les plus proches par similarité cosinus" do
      embeddings = FakeEmbeddings.new({
        "chat"   => [1.0, 0.0, 0.0],
        "chien"  => [0.9, 0.1, 0.0],
        "fusée"  => [0.0, 1.0, 0.0],
        "espace" => [0.0, 0.95, 0.1],
      })

      store = InMemoryVectorStore.new(embeddings)
      store.add_texts(["chat", "chien", "fusée", "espace"])

      store.size.should eq(4)

      # Recherche pour "félin" configuré proche de "chat"
      embeddings.mapping["félin"] = [0.99, 0.01, 0.0]
      results = store.similarity_search("félin", k: 2)

      results.size.should eq(2)
      results[0][0].page_content.should eq("chat")
      results[0][1].should be > 0.95
      results[1][0].page_content.should eq("chien")
    end

    it "supporte l'initialisation depuis documents avec métadonnées" do
      embeddings = FakeEmbeddings.new({
        "doc1" => [1.0, 0.0],
        "doc2" => [0.0, 1.0],
      })

      docs = [
        Core::Document.new("doc1", {"lang" => JSON::Any.new("fr")}),
        Core::Document.new("doc2", {"lang" => JSON::Any.new("en")}),
      ]

      store = InMemoryVectorStore.from_documents(docs, embeddings)
      store.size.should eq(2)

      embeddings.mapping["req"] = [1.0, 0.0]
      top = store.similarity_search("req", k: 1).first
      top[0].page_content.should eq("doc1")
      top[0].metadata["lang"].as_s.should eq("fr")
    end

    it "gère un store vide sans lever d'erreur" do
      store = InMemoryVectorStore.new(FakeEmbeddings.new)
      store.similarity_search("rien", k: 3).should be_empty
    end

    it "vide le magasin avec clear" do
      store = InMemoryVectorStore.new(FakeEmbeddings.new)
      store.add_texts(["un", "deux"])
      store.size.should eq(2)
      store.clear
      store.size.should eq(0)
    end

    describe "filtres de métadonnées" do
      it "ne retourne que les documents dont les métadonnées correspondent" do
        embeddings = FakeEmbeddings.new({
          "doc_a1" => [1.0, 0.0],
          "doc_b"  => [0.99, 0.01],
          "doc_a2" => [0.0, 1.0],
        })

        store = InMemoryVectorStore.new(embeddings)
        store.add_texts(
          ["doc_a1", "doc_b", "doc_a2"],
          [
            {"source" => JSON::Any.new("a")},
            {"source" => JSON::Any.new("b")},
            {"source" => JSON::Any.new("a")},
          ]
        )

        embeddings.mapping["req"] = [1.0, 0.0]
        results = store.similarity_search("req", k: 3, filter: {"source" => JSON::Any.new("a")})

        # « doc_b » est le plus proche de la requête après « doc_a1 » :
        # quel que soient les scores, seul le sous-ensemble « a » sort.
        results.map(&.[0].page_content).sort.should eq(["doc_a1", "doc_a2"])
        results.all? { |doc, _| doc.metadata["source"].as_s == "a" }.should be_true
      end

      it "une paire clé→valeur absente exclut le document" do
        embeddings = FakeEmbeddings.new({
          "avec" => [1.0, 0.0],
          "sans" => [0.0, 1.0],
        })

        store = InMemoryVectorStore.new(embeddings)
        store.add_texts(
          ["avec", "sans"],
          [
            {"source" => JSON::Any.new("a")},
            {"langue" => JSON::Any.new("fr")},
          ]
        )

        embeddings.mapping["req"] = [0.0, 1.0]
        results = store.similarity_search("req", k: 4, filter: {"source" => JSON::Any.new("a")})

        # « sans » serait le plus proche de la requête, mais la clé
        # « source » manque dans ses métadonnées → exclu.
        results.size.should eq(1)
        results.first[0].page_content.should eq("avec")
      end

      it "multi-paires : sémantique ET" do
        embeddings = FakeEmbeddings.new({
          "complet" => [0.0, 1.0],
          "partiel" => [1.0, 0.0],
        })

        store = InMemoryVectorStore.new(embeddings)
        store.add_texts(
          ["complet", "partiel"],
          [
            {"source" => JSON::Any.new("a"), "lang" => JSON::Any.new("fr")},
            {"source" => JSON::Any.new("a"), "lang" => JSON::Any.new("en")},
          ]
        )

        embeddings.mapping["req"] = [1.0, 0.0]
        results = store.similarity_search(
          "req", k: 4,
          filter: {"source" => JSON::Any.new("a"), "lang" => JSON::Any.new("fr")}
        )

        # « partiel » satisfait une seule paire sur deux alors qu'il est
        # le plus proche de la requête : la sémantique ET l'exclut.
        results.size.should eq(1)
        results.first[0].page_content.should eq("complet")
      end

      it "filtre + k : top-k PARMI les documents filtrés" do
        embeddings = FakeEmbeddings.new({
          "a1" => [0.9, 0.1],
          "a2" => [0.5, 0.5],
          "a3" => [0.0, 1.0],
          "b1" => [0.99, 0.0],
        })

        store = InMemoryVectorStore.new(embeddings)
        store.add_texts(
          ["a1", "a2", "a3", "b1"],
          [
            {"source" => JSON::Any.new("a")},
            {"source" => JSON::Any.new("a")},
            {"source" => JSON::Any.new("a")},
            {"source" => JSON::Any.new("b")},
          ]
        )

        embeddings.mapping["req"] = [1.0, 0.0]
        results = store.similarity_search("req", k: 2, filter: {"source" => JSON::Any.new("a")})

        # Le top-2 est pris parmi les seuls « a » : ni « b1 » (pourtant le
        # plus proche overall) ni « a3 » (le moins proche des « a »).
        results.map(&.[0].page_content).should eq(["a1", "a2"])
      end

      it "filtre nil : comportement inchangé" do
        embeddings = FakeEmbeddings.new({
          "doc1" => [1.0, 0.0],
          "doc2" => [0.0, 1.0],
        })

        store = InMemoryVectorStore.new(embeddings)
        store.add_texts(["doc1", "doc2"], [{"source" => JSON::Any.new("a")}, {"source" => JSON::Any.new("b")}])

        embeddings.mapping["req"] = [1.0, 0.0]
        sans_filtre = store.similarity_search("req", k: 2)
        avec_nil = store.similarity_search("req", k: 2, filter: nil)

        avec_nil.should eq(sans_filtre)
        avec_nil.map(&.[0].page_content).should eq(["doc1", "doc2"])
      end

      it "ensemble filtré vide : aucun appel d'embedding" do
        counting = CountingEmbeddings.new({"doc1" => [1.0, 0.0], "doc2" => [0.0, 1.0]})

        store = InMemoryVectorStore.new(counting)
        store.add_texts(["doc1", "doc2"], [{"source" => JSON::Any.new("a")}] * 2)
        counting.query_calls = 0 # les appels d'ingestion ne comptent pas

        results = store.similarity_search(
          "requête inconnue du mapping",
          k: 3,
          filter: {"source" => JSON::Any.new("zzz")}
        )

        results.should be_empty
        counting.query_calls.should eq(0)
      end
    end
  end
end
