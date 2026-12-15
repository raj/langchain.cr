require "../spec_helper"

module LangChain::Memory
  describe InMemoryChatHistory do
    it "adds messages and preserves the sequence" do
      history = InMemoryChatHistory.new
      history.add_user_message("Hello")
      history.add_ai_message("How can I help you?")

      history.messages.size.should eq(2)
      history.messages[0].should be_a(Core::HumanMessage)
      history.messages[0].content.should eq("Hello")
      history.messages[1].should be_a(Core::AIMessage)
      history.messages[1].content.should eq("How can I help you?")
    end

    it "supports the polymorphic JSON round-trip" do
      history = InMemoryChatHistory.new
      history.add_system_message("You are an assistant.")
      history.add_user_message("What time is it?")
      history.add_ai_message("It's noon.")

      json = history.to_json
      restored = InMemoryChatHistory.new.from_json(json)

      restored.should be_a(InMemoryChatHistory)
      restored.messages.size.should eq(3)
      restored.messages[0].should be_a(Core::SystemMessage)
      restored.messages[0].content.should eq("You are an assistant.")
      restored.messages[1].should be_a(Core::HumanMessage)
      restored.messages[1].content.should eq("What time is it?")
      restored.messages[2].should be_a(Core::AIMessage)
      restored.messages[2].content.should eq("It's noon.")
    end

    it "replaces existing content on load" do
      history = InMemoryChatHistory.new
      history.add_user_message("previous turn")

      history.from_json(%([{"role":"user","content":"a"},{"role":"assistant","content":"b"}]))
      history.messages.map(&.content).should eq(["a", "b"])
    end

    it "empties the history with clear" do
      history = InMemoryChatHistory.new
      history.add_user_message("test")
      history.clear
      history.messages.should be_empty
    end
  end

  describe WindowBufferMemory do
    it "rejects a window size k < 1" do
      expect_raises(ArgumentError, /k must be at least 1/) do
        WindowBufferMemory.new(0)
      end
    end

    it "keeps only the last k messages" do
      memory = WindowBufferMemory.new(k: 3)
      memory.add_user_message("m1")
      memory.add_ai_message("m2")
      memory.add_user_message("m3")
      memory.add_ai_message("m4")

      memory.messages.size.should eq(3)
      memory.messages.map(&.content).should eq(["m2", "m3", "m4"])
    end

    it "supports the JSON round-trip with a sliding window" do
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
