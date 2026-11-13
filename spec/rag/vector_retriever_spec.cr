require "../spec_helper"
require "../support/fake_embeddings"
require "../support/echo_model"

module LangChain::RAG
  describe VectorRetriever do
    it "s'instancie depuis le store via as_retriever" do
      embeddings = FakeEmbeddings.new({
        "nantes" => [1.0, 0.0],
        "paris"  => [0.0, 1.0],
      })
      store = InMemoryVectorStore.new(embeddings)
      store.add_texts(["nantes", "paris"])

      retriever = store.as_retriever(k: 1)
      retriever.k.should eq(1)

      embeddings.mapping["ouest"] = [0.98, 0.02]
      docs = retriever.invoke("ouest")
      docs.size.should eq(1)
      docs.first.page_content.should eq("nantes")
    end

    it "se compose dans une chaîne LCEL avec l'opérateur pipe (|)" do
      embeddings = FakeEmbeddings.new({
        "Crystal est typé et compilé."        => [1.0, 0.0],
        "Python est interprété et dynamique." => [0.0, 1.0],
      })
      store = InMemoryVectorStore.new(embeddings)
      store.add_texts([
        "Crystal est typé et compilé.",
        "Python est interprété et dynamique.",
      ])

      retriever = store.as_retriever(k: 1)

      format_docs = Core::LambdaRunnable(Array(Core::Document), String).new do |docs|
        docs.map(&.page_content).join("\n")
      end

      # Composition LCEL : Retriever | Formatter
      chain = retriever | format_docs

      embeddings.mapping["compilateur"] = [0.99, 0.01]
      output = chain.invoke("compilateur")
      output.should eq("Crystal est typé et compilé.")
    end

    it "s'intègre dans un pipeline RAG complet avec PromptTemplate et BaseChatModel" do
      embeddings = FakeEmbeddings.new({
        "Documentation LangChain Crystal" => [1.0, 0.0],
      })
      store = InMemoryVectorStore.new(embeddings)
      store.add_texts(["Documentation LangChain Crystal"])
      retriever = store.as_retriever(k: 1)

      to_prompt = Core::LambdaRunnable(Array(Core::Document), Hash(String, String)).new do |docs|
        {"contexte" => docs.first.page_content}
      end

      template = Core::PromptTemplate.from_template("Réponds selon le contexte :\n{contexte}")
      model = EchoModel.new
      parser = Core::StringOutputParser.new

      rag_pipeline = retriever | to_prompt | template | model | parser

      embeddings.mapping["cherche"] = [1.0, 0.0]
      response = rag_pipeline.invoke("cherche")
      response.should eq("Réponds selon le contexte :\nDocumentation LangChain Crystal")
    end

    it "transmet son filtre de métadonnées au store" do
      embeddings = FakeEmbeddings.new({
        "guide crystal" => [1.0, 0.0],
        "guide python"  => [0.9, 0.1],
        "tuto python"   => [0.0, 1.0],
      })

      store = InMemoryVectorStore.new(embeddings)
      store.add_texts(
        ["guide crystal", "guide python", "tuto python"],
        [
          {"lang" => JSON::Any.new("crystal")},
          {"lang" => JSON::Any.new("python")},
          {"lang" => JSON::Any.new("python")},
        ]
      )

      retriever = store.as_retriever(k: 2, filter: {"lang" => JSON::Any.new("python")})
      retriever.filter.should eq({"lang" => JSON::Any.new("python")})

      # « guide crystal » est le plus proche de la requête mais exclu
      # par le filtre : le top-2 se fait parmi les seuls documents python.
      embeddings.mapping["question"] = [1.0, 0.0]
      docs = retriever.invoke("question")
      docs.map(&.page_content).should eq(["guide python", "tuto python"])
    end

    it "se compose en chaîne LCEL tout en filtrant" do
      embeddings = FakeEmbeddings.new({
        "doc officiel"  => [1.0, 0.0],
        "doc brouillon" => [0.95, 0.05],
      })

      store = InMemoryVectorStore.new(embeddings)
      store.add_texts(
        ["doc officiel", "doc brouillon"],
        [
          {"statut" => JSON::Any.new("publié")},
          {"statut" => JSON::Any.new("brouillon")},
        ]
      )

      retriever = store.as_retriever(k: 1, filter: {"statut" => JSON::Any.new("publié")})
      format_docs = Core::LambdaRunnable(Array(Core::Document), String).new do |docs|
        docs.map(&.page_content).join("\n")
      end

      chain = retriever | format_docs

      embeddings.mapping["recherche"] = [0.96, 0.04]
      chain.invoke("recherche").should eq("doc officiel")
    end
  end
end
