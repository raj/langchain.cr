require "../spec_helper"

module LangChain::Memory
  describe InMemoryChatHistory do
    it "ajoute des messages et conserve la séquence" do
      history = InMemoryChatHistory.new
      history.add_user_message("Bonjour")
      history.add_ai_message("Comment puis-je vous aider ?")

      history.messages.size.should eq(2)
      history.messages[0].should be_a(Core::HumanMessage)
      history.messages[0].content.should eq("Bonjour")
      history.messages[1].should be_a(Core::AIMessage)
      history.messages[1].content.should eq("Comment puis-je vous aider ?")
    end

    it "supporte le round-trip JSON polymorphe" do
      history = InMemoryChatHistory.new
      history.add_system_message("Tu es un assistant.")
      history.add_user_message("Quelle heure est-il ?")
      history.add_ai_message("Il est midi.")

      json = history.to_json
      restored = InMemoryChatHistory.new.from_json(json)

      restored.should be_a(InMemoryChatHistory)
      restored.messages.size.should eq(3)
      restored.messages[0].should be_a(Core::SystemMessage)
      restored.messages[0].content.should eq("Tu es un assistant.")
      restored.messages[1].should be_a(Core::HumanMessage)
      restored.messages[1].content.should eq("Quelle heure est-il ?")
      restored.messages[2].should be_a(Core::AIMessage)
      restored.messages[2].content.should eq("Il est midi.")
    end

    it "remplace le contenu existant au chargement" do
      history = InMemoryChatHistory.new
      history.add_user_message("ancien tour")

      history.from_json(%([{"role":"user","content":"a"},{"role":"assistant","content":"b"}]))
      history.messages.map(&.content).should eq(["a", "b"])
    end

    it "vide l'historique avec clear" do
      history = InMemoryChatHistory.new
      history.add_user_message("test")
      history.clear
      history.messages.should be_empty
    end
  end

  describe WindowBufferMemory do
    it "rejette une taille de fenêtre k < 1" do
      expect_raises(ArgumentError, /k doit être au moins égal à 1/) do
        WindowBufferMemory.new(0)
      end
    end

    it "ne conserve que les k derniers messages" do
      memory = WindowBufferMemory.new(k: 3)
      memory.add_user_message("m1")
      memory.add_ai_message("m2")
      memory.add_user_message("m3")
      memory.add_ai_message("m4")

      memory.messages.size.should eq(3)
      memory.messages.map(&.content).should eq(["m2", "m3", "m4"])
    end

    it "supporte le round-trip JSON avec fenêtre glissante" do
      memory = WindowBufferMemory.new(k: 2)
      memory.add_user_message("1")
      memory.add_ai_message("2")
      memory.add_user_message("3")

      restored = WindowBufferMemory.new(k: 2).from_json(memory.to_json)
      restored.messages.size.should eq(2)
      restored.messages.map(&.content).should eq(["2", "3"])
    end
  end
end
