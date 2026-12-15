require "../spec_helper"
require "../support/fake_embeddings"

# Call counter to prove that an empty pre-filter never reaches
# the embeddings model.
class CountingEmbeddings < FakeEmbeddings
  property query_calls = 0

  def embed_query(text : String) : Array(Float64)
    @query_calls += 1
    super
  end
end

module LangChain::RAG
  describe MathUtils do
    it "computes 1.0 for identical vectors" do
      vec = [1.0, 2.0, 3.0]
      MathUtils.cosine_similarity(vec, vec).should be_close(1.0, 1e-6)
    end

    it "computes 0.0 for orthogonal vectors" do
      a = [1.0, 0.0]
      b = [0.0, 1.0]
      MathUtils.cosine_similarity(a, b).should be_close(0.0, 1e-6)
    end

    it "computes -1.0 for opposite vectors" do
      a = [1.0, 0.0]
      b = [-1.0, 0.0]
      MathUtils.cosine_similarity(a, b).should be_close(-1.0, 1e-6)
    end

    it "returns 0.0 if one of the vectors is the zero vector" do
      a = [0.0, 0.0]
      b = [1.0, 2.0]
      MathUtils.cosine_similarity(a, b).should eq(0.0)
    end

    it "raises ArgumentError on differing dimensions" do
      expect_raises(ArgumentError, /same dimension/) do
        MathUtils.cosine_similarity([1.0], [1.0, 2.0])
      end
    end
  end

  describe InMemoryVectorStore do
    it "adds documents and retrieves the closest ones by cosine similarity" do
      embeddings = FakeEmbeddings.new({
        "cat"    => [1.0, 0.0, 0.0],
        "dog"    => [0.9, 0.1, 0.0],
        "rocket" => [0.0, 1.0, 0.0],
        "space"  => [0.0, 0.95, 0.1],
      })

      store = InMemoryVectorStore.new(embeddings)
      store.add_texts(["cat", "dog", "rocket", "space"])

      store.size.should eq(4)

      # Search for "feline" configured close to "cat"
      embeddings.mapping["feline"] = [0.99, 0.01, 0.0]
      results = store.similarity_search("feline", k: 2)

      results.size.should eq(2)
      results[0][0].page_content.should eq("cat")
      results[0][1].should be > 0.95
      results[1][0].page_content.should eq("dog")
    end

    it "supports initialization from documents with metadata" do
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

    it "handles an empty store without raising an error" do
      store = InMemoryVectorStore.new(FakeEmbeddings.new)
      store.similarity_search("nothing", k: 3).should be_empty
    end

    it "empties the store with clear" do
      store = InMemoryVectorStore.new(FakeEmbeddings.new)
      store.add_texts(["one", "two"])
      store.size.should eq(2)
      store.clear
      store.size.should eq(0)
    end

    describe "metadata filters" do
      it "returns only documents whose metadata matches" do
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

        # "doc_b" is the closest to the query after "doc_a1":
        # whatever the scores, only the "a" subset comes out.
        results.map(&.[0].page_content).sort.should eq(["doc_a1", "doc_a2"])
        results.all? { |doc, _| doc.metadata["source"].as_s == "a" }.should be_true
      end

      it "a missing key→value pair excludes the document" do
        embeddings = FakeEmbeddings.new({
          "with"    => [1.0, 0.0],
          "without" => [0.0, 1.0],
        })

        store = InMemoryVectorStore.new(embeddings)
        store.add_texts(
          ["with", "without"],
          [
            {"source" => JSON::Any.new("a")},
            {"language" => JSON::Any.new("fr")},
          ]
        )

        embeddings.mapping["req"] = [0.0, 1.0]
        results = store.similarity_search("req", k: 4, filter: {"source" => JSON::Any.new("a")})

        # "without" would be the closest to the query, but the "source" key
        # is missing from its metadata → excluded.
        results.size.should eq(1)
        results.first[0].page_content.should eq("with")
      end

      it "multi-pair: AND semantics" do
        embeddings = FakeEmbeddings.new({
          "complete" => [0.0, 1.0],
          "partial"  => [1.0, 0.0],
        })

        store = InMemoryVectorStore.new(embeddings)
        store.add_texts(
          ["complete", "partial"],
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

        # "partial" satisfies only one of the two pairs even though it is
        # the closest to the query: AND semantics excludes it.
        results.size.should eq(1)
        results.first[0].page_content.should eq("complete")
      end

      it "filter + k: top-k AMONG the filtered documents" do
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

        # The top-2 is taken among the "a" documents only: neither "b1" (even though
        # the closest overall) nor "a3" (the least close of the "a" ones).
        results.map(&.[0].page_content).should eq(["a1", "a2"])
      end

      it "nil filter: unchanged behaviour" do
        embeddings = FakeEmbeddings.new({
          "doc1" => [1.0, 0.0],
          "doc2" => [0.0, 1.0],
        })

        store = InMemoryVectorStore.new(embeddings)
        store.add_texts(["doc1", "doc2"], [{"source" => JSON::Any.new("a")}, {"source" => JSON::Any.new("b")}])

        embeddings.mapping["req"] = [1.0, 0.0]
        without_filter = store.similarity_search("req", k: 2)
        with_nil = store.similarity_search("req", k: 2, filter: nil)

        with_nil.should eq(without_filter)
        with_nil.map(&.[0].page_content).should eq(["doc1", "doc2"])
      end

      it "empty filtered set: no embedding call" do
        counting = CountingEmbeddings.new({"doc1" => [1.0, 0.0], "doc2" => [0.0, 1.0]})

        store = InMemoryVectorStore.new(counting)
        store.add_texts(["doc1", "doc2"], [{"source" => JSON::Any.new("a")}] * 2)
        counting.query_calls = 0 # ingestion calls do not count

        results = store.similarity_search(
          "query unknown to the mapping",
          k: 3,
          filter: {"source" => JSON::Any.new("zzz")}
        )

        results.should be_empty
        counting.query_calls.should eq(0)
      end
    end
  end
end
