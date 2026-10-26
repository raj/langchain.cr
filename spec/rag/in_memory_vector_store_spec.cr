require "../spec_helper"
require "../support/fake_embeddings"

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
  end
end
