require "file_utils"
require "../spec_helper"
require "../support/scripted_chat_model"

# Unique temporary path per test, deleted in ensure blocks.
def file_history_path : String
  File.join(Dir.tempdir, "langchain-fch-#{Random.rand(UInt64::MAX)}.json")
end

module LangChain::Memory
  describe FileChatHistory do
    it "full round-trip: subtypes, tool_calls and usage preserved" do
      path = file_history_path
      begin
        h1 = FileChatHistory.new(path)
        tool_call = Core::ToolCall.new("call_1", "calc", %({"x": 1}))
        h1.add_system_message("You are helpful.")
        h1.add_user_message("Hello")
        h1.add_message(Core::AIMessage.new("I'm calculating",
          tool_calls: [tool_call], usage: Core::TokenUsage.new(10, 5, 15)))
        h1.add_message(Core::ToolMessage.new("42", tool_call_id: "call_1", name: "calc"))

        h2 = FileChatHistory.new(path) # "restart"
        h2.messages.size.should eq(4)
        h2.messages[0].should be_a(Core::SystemMessage)
        h2.messages[1].should be_a(Core::HumanMessage)
        ai = h2.messages[2].as(Core::AIMessage)
        ai.tool_calls.not_nil!.first.name.should eq("calc")
        ai.usage.not_nil!.total_tokens.should eq(15)
        h2.messages[3].should be_a(Core::ToolMessage)
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "missing file: empty history, no error" do
      path = file_history_path
      begin
        FileChatHistory.new(path).messages.should be_empty
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "corrupt file: PersistenceError carrying the path" do
      path = file_history_path
      begin
        File.write(path, "{not json")
        ex = expect_raises(Errors::PersistenceError) { FileChatHistory.new(path) }
        ex.message.not_nil!.should contain("Corrupted")
        ex.message.not_nil!.should contain(path)

        # "content" corruption: valid JSON but a message without a role
        File.write(path, %([{"content": "no role"}]))
        expect_raises(Errors::PersistenceError, /Corrupted/) { FileChatHistory.new(path) }

        # non-object elements: typed PersistenceError (no raw Exception)
        File.write(path, %(["hello"]))
        expect_raises(Errors::PersistenceError, /Corrupted/) { FileChatHistory.new(path) }
        File.write(path, %([1]))
        expect_raises(Errors::PersistenceError, /Corrupted/) { FileChatHistory.new(path) }
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "window: the file keeps EVERYTHING, the view exposes only the latest" do
      path = file_history_path
      begin
        h = FileChatHistory.new(path, window: 3)
        10.times { |i| h.add_user_message("m#{i}") }

        h.messages.map(&.content).should eq(["m7", "m8", "m9"])
        FileChatHistory.new(path).messages.size.should eq(10) # no window: everything
        FileChatHistory.new(path, window: 2).messages.map(&.content).should eq(["m8", "m9"])
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "clear empties memory AND the file" do
      path = file_history_path
      begin
        h = FileChatHistory.new(path)
        h.add_user_message("a")
        h.add_ai_message("b")
        h.clear

        h.messages.should be_empty
        File.read(path).should eq("[]")
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "concurrency: 2 fibers × 50 additions — final file valid and complete" do
      path = file_history_path
      begin
        history = FileChatHistory.new(path)
        done = Channel(Nil).new
        2.times do |fiber_id|
          spawn do
            50.times { |i| history.add_user_message("f#{fiber_id}-#{i}") }
            done.send(nil)
          end
        end
        2.times { done.receive }

        history.messages.size.should eq(100)
        Array(Core::Message).from_json(File.read(path)).size.should eq(100)
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "no temporary file is left behind after mutations" do
      path = file_history_path
      begin
        history = FileChatHistory.new(path)
        5.times { |i| history.add_user_message("m#{i}") }
        history.clear
        3.times { |i| history.add_user_message("r#{i}") }

        Dir.glob("#{path}.tmp*").should be_empty
      ensure
        File.delete(path) if File.exists?(path)
        Dir.glob("#{path}.tmp*").each { |tmp| File.delete(tmp) rescue nil }
      end
    end

    it "from_json replaces the conversation in one write, intact if the JSON is invalid" do
      path = file_history_path
      begin
        history = FileChatHistory.new(path)
        history.add_user_message("previous")

        source = InMemoryChatHistory.new
        source.add_user_message("q")
        source.add_ai_message("r")
        history.from_json(source.to_json)
        FileChatHistory.new(path).messages.map(&.content).should eq(["q", "r"])

        expect_raises(JSON::ParseException) { history.from_json("[{broken") }
        FileChatHistory.new(path).messages.map(&.content).should eq(["q", "r"])
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "messages returns a copy: mutating it does not alter the history" do
      path = file_history_path
      begin
        history = FileChatHistory.new(path)
        history.add_user_message("a")
        history.messages << Core::HumanMessage.new("ghost")
        history.messages.size.should eq(1)
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "add_messages persists a batch at once" do
      path = file_history_path
      begin
        history = FileChatHistory.new(path)
        history.add_messages([Core::HumanMessage.new("a"), Core::AIMessage.new("b")] of Core::Message)
        FileChatHistory.new(path).messages.map(&.content).should eq(["a", "b"])
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "a failed write is not applied in memory (memory = file)" do
      # Review: the message stayed in memory despite the PersistenceError —
      # a later successful write would have persisted it anyway.
      dir = File.join(Dir.tempdir, "langchain-fch-dir-#{Random.rand(UInt64::MAX)}")
      Dir.mkdir(dir)
      begin
        history = FileChatHistory.new(File.join(dir, "chat.json"))
        history.add_user_message("a")
        FileUtils.rm_rf(dir) # every write now fails

        expect_raises(Errors::PersistenceError) { history.add_user_message("b") }
        expect_raises(Errors::PersistenceError) do
          history.add_messages([Core::HumanMessage.new("c")] of Core::Message)
        end
        expect_raises(Errors::PersistenceError) { history.clear }
        history.messages.map(&.content).should eq(["a"])
      ensure
        FileUtils.rm_rf(dir)
      end
    end

    it "to_json exports the FULL history despite the window (lossless round-trip)" do
      # Review: to_json serialized the windowed view — from_json(to_json)
      # would have permanently erased the rest of the file.
      path = file_history_path
      begin
        history = FileChatHistory.new(path, window: 2)
        5.times { |i| history.add_user_message("m#{i}") }
        history.messages.size.should eq(2)

        Array(Core::Message).from_json(history.to_json).size.should eq(5)
        history.from_json(history.to_json)
        FileChatHistory.new(path).messages.size.should eq(5)
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "rejects a window < 1" do
      expect_raises(ArgumentError, /window must be at least 1/) do
        FileChatHistory.new(file_history_path, window: 0)
      end
    end

    it "an agent persists its context between two instances (reload)" do
      path = file_history_path
      begin
        registry = Core::ToolRegistry.new

        # Turn 1: fresh file history
        model1 = ScriptedChatModel.new([Core::AIMessage.new("Nice to meet you Bob!")])
        LangChain::Agents::ToolCallingAgent.new(
          model: model1, tools: registry,
          history: FileChatHistory.new(path)
        ).run("My name is Bob")

        # "Restart": a new instance reloads the file
        model2 = ScriptedChatModel.new([Core::AIMessage.new("Your name is Bob.")])
        LangChain::Agents::ToolCallingAgent.new(
          model: model2, tools: registry,
          history: FileChatHistory.new(path)
        ).run("What is my first name?")

        # Turn 2 saw turn 1's context via disk
        model2.calls.first.map(&.content).should contain("My name is Bob")
        model2.calls.first.map(&.content).should contain("Nice to meet you Bob!")
      ensure
        File.delete(path) if File.exists?(path)
      end
    end
  end
end
