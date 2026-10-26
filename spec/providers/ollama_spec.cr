require "../spec_helper"
require "./support/stub_server"

module LangChain::Providers
  describe OllamaChatModel do
    it "cible l'endpoint compatible OpenAI local par défaut" do
      model = OllamaChatModel.new("llama3.1")
      model.base_url.should eq("http://localhost:11434/v1")
    end

    it "invoque via le transport compatible OpenAI (sans clé réelle)" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion("réponse locale")
      end.start

      model = OllamaChatModel.new("llama3.1", base_url: server.base_url)
      ai = model.invoke([Core::HumanMessage.new("salut")] of Core::Message)

      ai.content.should eq("réponse locale")
      server.last_path.should eq("/chat/completions")
      server.last_authorization.should eq("Bearer ollama") # jeton factice accepté par Ollama
      JSON.parse(server.last_body)["model"].as_s.should eq("llama3.1")
      server.close
    end
  end

  describe OpenAIChatModel do
    it "utilise l'endpoint OpenAI officiel par défaut" do
      model = OpenAIChatModel.new("gpt-4o-mini")
      model.base_url.should eq("https://api.openai.com/v1")
    end
  end
end
