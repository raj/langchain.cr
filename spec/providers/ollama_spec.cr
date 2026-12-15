require "../spec_helper"
require "./support/stub_server"

module LangChain::Providers
  describe OllamaChatModel do
    it "targets the default local OpenAI-compatible endpoint" do
      model = OllamaChatModel.new("llama3.1")
      model.base_url.should eq("http://localhost:11434/v1")
    end

    it "invokes via the OpenAI-compatible transport (no real key)" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion("local response")
      end.start

      model = OllamaChatModel.new("llama3.1", base_url: server.base_url)
      ai = model.invoke([Core::HumanMessage.new("hi")] of Core::Message)

      ai.content.should eq("local response")
      server.last_path.should eq("/chat/completions")
      server.last_authorization.should eq("Bearer ollama") # dummy token accepted by Ollama
      JSON.parse(server.last_body)["model"].as_s.should eq("llama3.1")
      server.close
    end
  end

  describe OpenAIChatModel do
    it "uses the official OpenAI endpoint by default" do
      model = OpenAIChatModel.new("gpt-4o-mini")
      model.base_url.should eq("https://api.openai.com/v1")
    end
  end
end
