require "../spec_helper"

def build_conversation : Array(LangChain::Core::Message)
  tc = LangChain::Core::ToolCall.new(id: "call_1", name: "calc", arguments: %({"expression": "2+2"}))
  msgs = [] of LangChain::Core::Message
  msgs << LangChain::Core::SystemMessage.new("Tu es utile.")
  msgs << LangChain::Core::HumanMessage.new("Bonjour")
  msgs << LangChain::Core::AIMessage.new("je calcule", tool_calls: [tc], usage: LangChain::Core::TokenUsage.new(10, 5, 15))
  msgs << LangChain::Core::ToolMessage.new("4", tool_call_id: "call_1", name: "calc")
  msgs
end

describe LangChain::Core::MessageRole do
  it "sérialise en minuscule" do
    LangChain::Core::MessageRole::System.to_s.should eq("system")
    LangChain::Core::MessageRole::User.to_s.should eq("user")
    LangChain::Core::MessageRole::Assistant.to_s.should eq("assistant")
    LangChain::Core::MessageRole::Tool.to_s.should eq("tool")
  end

  it "relit depuis sa forme sérialisée" do
    LangChain::Core::MessageRole.from_s("assistant").should eq(LangChain::Core::MessageRole::Assistant)
    LangChain::Core::MessageRole.from_s("tool").should eq(LangChain::Core::MessageRole::Tool)
  end
end

describe LangChain::Core::Message do
  it "expose le rôle et le contenu" do
    msg = LangChain::Core::HumanMessage.new("salut")
    msg.role.should eq(LangChain::Core::MessageRole::User)
    msg.content.should eq("salut")
  end

  it "possède l'égalité structurelle" do
    LangChain::Core::SystemMessage.new("x").should eq(LangChain::Core::SystemMessage.new("x"))
    LangChain::Core::SystemMessage.new("x").should_not eq(LangChain::Core::SystemMessage.new("y"))
  end

  it "omet les nilables du JSON (payload compatible OpenAI)" do
    LangChain::Core::AIMessage.new("coucou").to_json.should eq(%({"role":"assistant","content":"coucou"}))
    LangChain::Core::ToolMessage.new("4", tool_call_id: "c1").to_json.should_not contain("name")
  end

  it "sérialise les tool_calls et l'usage" do
    json = build_conversation[2].to_json
    json.should contain(%("tool_calls":[{"id":"call_1","type":"function"))
    json.should contain(%("usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}))
  end

  describe "fabrique polymorphe" do
    it "parse chaque rôle vers son sous-type" do
      LangChain::Core::Message.parse(%({"role":"system","content":"s"})).should be_a(LangChain::Core::SystemMessage)
      LangChain::Core::Message.parse(%({"role":"user","content":"u"})).should be_a(LangChain::Core::HumanMessage)
      LangChain::Core::Message.parse(%({"role":"tool","content":"r","tool_call_id":"c1"})).should be_a(LangChain::Core::ToolMessage)
    end

    it "préserve les tool_calls et l'usage après relecture" do
      parsed = LangChain::Core::Message.parse(build_conversation[2].to_json).as(LangChain::Core::AIMessage)
      parsed.has_tool_calls?.should be_true
      parsed.tool_calls.not_nil!.first.name.should eq("calc")
      parsed.usage.not_nil!.total_tokens.should eq(15)
    end

    it "rejette les rôles inconnus" do
      expect_raises(ArgumentError, /Rôle de message inconnu/) do
        LangChain::Core::Message.parse(%({"role":"robot","content":"??"}))
      end
    end

    it "rejette un message sans champ role avec une erreur explicite" do
      expect_raises(ArgumentError, /sans champ 'role'/) do
        LangChain::Core::Message.parse(%({"content":"sans rôle"}))
      end
    end

    it "relit une conversation complète via Array(Message).from_json" do
      original = build_conversation
      parsed = Array(LangChain::Core::Message).from_json(original.to_json)
      parsed.size.should eq(4)
      parsed[0].should be_a(LangChain::Core::SystemMessage)
      parsed[1].should be_a(LangChain::Core::HumanMessage)
      parsed[2].should be_a(LangChain::Core::AIMessage)
      parsed[3].should be_a(LangChain::Core::ToolMessage)
      parsed.map(&.content).should eq(original.map(&.content))
    end
  end

  describe "ToolMessage#status" do
    it "vaut Success par défaut, émis explicitement dans le JSON" do
      msg = LangChain::Core::ToolMessage.new("4", tool_call_id: "c1")
      msg.status.success?.should be_true
      msg.error?.should be_false
      msg.to_json.should eq(%({"role":"tool","content":"4","tool_call_id":"c1","status":"success"}))
    end

    it "émet status=error et le préserve à la relecture polymorphe" do
      msg = LangChain::Core::ToolMessage.new("boom", tool_call_id: "c1",
        status: LangChain::Core::ToolMessage::Status::Error)
      msg.to_json.should contain(%("status":"error"))
      parsed = LangChain::Core::Message.parse(msg.to_json).as(LangChain::Core::ToolMessage)
      parsed.error?.should be_true
      parsed.should eq(msg)
    end

    it "relit un JSON sans status en Success (défaut)" do
      parsed = LangChain::Core::Message.parse(%({"role":"tool","content":"r","tool_call_id":"c1"}))
      parsed.as(LangChain::Core::ToolMessage).status.success?.should be_true
    end
  end

  describe "AIMessage" do
    it "has_tool_calls? distingue vide et absent" do
      LangChain::Core::AIMessage.new("x").has_tool_calls?.should be_false
      LangChain::Core::AIMessage.new("x", tool_calls: [] of LangChain::Core::ToolCall).has_tool_calls?.should be_false
      LangChain::Core::AIMessage.new("x", tool_calls: [LangChain::Core::ToolCall.new("a", "f", "{}")]).has_tool_calls?.should be_true
    end
  end

  describe "AIMessageChunk" do
    it "fusionne le contenu et les fragments d'outils via +" do
      t1 = LangChain::Core::ToolCallChunk.new(0, id: "c1", name: "weather", arguments_delta: %({"ci))
      t2 = LangChain::Core::ToolCallChunk.new(0, arguments_delta: %(ty": "Paris"}))
      a = LangChain::Core::AIMessageChunk.new("Bon")
      b = LangChain::Core::AIMessageChunk.new("jour", tool_call_chunks: [t1])
      c = LangChain::Core::AIMessageChunk.new(" !", tool_call_chunks: [t2])

      merged = (a + b) + c
      merged.delta_content.should eq("Bonjour !")
      merged.tool_call_chunks.not_nil!.size.should eq(2)
    end

    it "fusionne avec des chunks sans outils" do
      (LangChain::Core::AIMessageChunk.new("a") + LangChain::Core::AIMessageChunk.new("b"))
        .delta_content.should eq("ab")
    end
  end

  describe LangChain::Core::ToolCall do
    it "possède un constructeur ergonomique" do
      tc = LangChain::Core::ToolCall.new("call_9", "search", %({"q": "crystal"}))
      tc.id.should eq("call_9")
      tc.name.should eq("search")
      tc.arguments.should eq(%({"q": "crystal"}))
      tc.to_json.should contain(%("type":"function"))
    end
  end

  describe LangChain::Core::TokenUsage do
    it "s'additionne (cumul sur un batch)" do
      a = LangChain::Core::TokenUsage.new(10, 5, 15)
      b = LangChain::Core::TokenUsage.new(1, 2, 3)
      (a + b).total_tokens.should eq(18)
    end
  end
end
