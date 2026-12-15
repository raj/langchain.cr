require "../spec_helper"
require "../support/fake_embeddings"
require "../support/echo_model"

module LangChain::RAG
  describe VectorRetriever do
    it "instantiates from the store via as_retriever" do
      embeddings = FakeEmbeddings.new({
        "nantes" => [1.0, 0.0],
        "paris"  => [0.0, 1.0],
      })
      store = InMemoryVectorStore.new(embeddings)
      store.add_texts(["nantes", "paris"])

      retriever = store.as_retriever(k: 1)
      retriever.k.should eq(1)

      embeddings.mapping["west"] = [0.98, 0.02]
      docs = retriever.invoke("west")
      docs.size.should eq(1)
      docs.first.page_content.should eq("nantes")
    end

    it "composes into an LCEL chain with the pipe operator (|)" do
      embeddings = FakeEmbeddings.new({
        "Crystal is typed and compiled."     => [1.0, 0.0],
        "Python is interpreted and dynamic." => [0.0, 1.0],
      })
      store = InMemoryVectorStore.new(embeddings)
      store.add_texts([
        "Crystal is typed and compiled.",
        "Python is interpreted and dynamic.",
      ])

      retriever = store.as_retriever(k: 1)

      format_docs = Core::LambdaRunnable(Array(Core::Document), String).new do |docs|
        docs.map(&.page_content).join("\n")
      end

      # LCEL composition: Retriever | Formatter
      chain = retriever | format_docs

      embeddings.mapping["compiler"] = [0.99, 0.01]
      output = chain.invoke("compiler")
      output.should eq("Crystal is typed and compiled.")
    end

    it "integrates into a full RAG pipeline with PromptTemplate and BaseChatModel" do
      embeddings = FakeEmbeddings.new({
        "Documentation LangChain Crystal" => [1.0, 0.0],
      })
      store = InMemoryVectorStore.new(embeddings)
      store.add_texts(["Documentation LangChain Crystal"])
      retriever = store.as_retriever(k: 1)

      to_prompt = Core::LambdaRunnable(Array(Core::Document), Hash(String, String)).new do |docs|
        {"context" => docs.first.page_content}
      end

      template = Core::PromptTemplate.from_template("Answer based on the context:\n{context}")
      model = EchoModel.new
      parser = Core::StringOutputParser.new

      rag_pipeline = retriever | to_prompt | template | model | parser

      embeddings.mapping["search"] = [1.0, 0.0]
      response = rag_pipeline.invoke("search")
      response.should eq("Answer based on the context:\nDocumentation LangChain Crystal")
    end

    it "passes its metadata filter to the store" do
      embeddings = FakeEmbeddings.new({
        "crystal guide"   => [1.0, 0.0],
        "python guide"    => [0.9, 0.1],
        "python tutorial" => [0.0, 1.0],
      })

      store = InMemoryVectorStore.new(embeddings)
      store.add_texts(
        ["crystal guide", "python guide", "python tutorial"],
        [
          {"lang" => JSON::Any.new("crystal")},
          {"lang" => JSON::Any.new("python")},
          {"lang" => JSON::Any.new("python")},
        ]
      )

      retriever = store.as_retriever(k: 2, filter: {"lang" => JSON::Any.new("python")})
      retriever.filter.should eq({"lang" => JSON::Any.new("python")})

      # "crystal guide" is the closest to the query but excluded
      # by the filter: the top-2 is taken among the python documents only.
      embeddings.mapping["question"] = [1.0, 0.0]
      docs = retriever.invoke("question")
      docs.map(&.page_content).should eq(["python guide", "python tutorial"])
    end

    it "composes into an LCEL chain while filtering" do
      embeddings = FakeEmbeddings.new({
        "official doc" => [1.0, 0.0],
        "draft doc"    => [0.95, 0.05],
      })

      store = InMemoryVectorStore.new(embeddings)
      store.add_texts(
        ["official doc", "draft doc"],
        [
          {"status" => JSON::Any.new("published")},
          {"status" => JSON::Any.new("draft")},
        ]
      )

      retriever = store.as_retriever(k: 1, filter: {"status" => JSON::Any.new("published")})
      format_docs = Core::LambdaRunnable(Array(Core::Document), String).new do |docs|
        docs.map(&.page_content).join("\n")
      end

      chain = retriever | format_docs

      embeddings.mapping["search"] = [0.96, 0.04]
      chain.invoke("search").should eq("official doc")
    end
  end
end
