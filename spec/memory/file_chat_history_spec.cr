require "file_utils"
require "../spec_helper"
require "../support/scripted_chat_model"

# Chemin temporaire unique par test, supprimé dans les blocs ensure.
def file_history_path : String
  File.join(Dir.tempdir, "langchain-fch-#{Random.rand(UInt64::MAX)}.json")
end

module LangChain::Memory
  describe FileChatHistory do
    it "round-trip complet : sous-types, tool_calls et usage préservés" do
      path = file_history_path
      begin
        h1 = FileChatHistory.new(path)
        tool_call = Core::ToolCall.new("call_1", "calc", %({"x": 1}))
        h1.add_system_message("Tu es utile.")
        h1.add_user_message("Bonjour")
        h1.add_message(Core::AIMessage.new("je calcule",
          tool_calls: [tool_call], usage: Core::TokenUsage.new(10, 5, 15)))
        h1.add_message(Core::ToolMessage.new("42", tool_call_id: "call_1", name: "calc"))

        h2 = FileChatHistory.new(path) # « redémarrage »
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

    it "fichier absent : historique vide, sans erreur" do
      path = file_history_path
      begin
        FileChatHistory.new(path).messages.should be_empty
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "fichier corrompu : PersistenceError portant le chemin" do
      path = file_history_path
      begin
        File.write(path, "{pas du json")
        ex = expect_raises(Errors::PersistenceError) { FileChatHistory.new(path) }
        ex.message.not_nil!.should contain("corrompu")
        ex.message.not_nil!.should contain(path)

        # corruption « de contenu » : JSON valide mais message sans rôle
        File.write(path, %([{"content": "sans rôle"}]))
        expect_raises(Errors::PersistenceError, /corrompu/) { FileChatHistory.new(path) }

        # éléments non objets : PersistenceError typée (pas d'Exception brute)
        File.write(path, %(["hello"]))
        expect_raises(Errors::PersistenceError, /corrompu/) { FileChatHistory.new(path) }
        File.write(path, %([1]))
        expect_raises(Errors::PersistenceError, /corrompu/) { FileChatHistory.new(path) }
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "window : le fichier garde TOUT, la vue n'expose que les derniers" do
      path = file_history_path
      begin
        h = FileChatHistory.new(path, window: 3)
        10.times { |i| h.add_user_message("m#{i}") }

        h.messages.map(&.content).should eq(["m7", "m8", "m9"])
        FileChatHistory.new(path).messages.size.should eq(10) # sans fenêtre : tout
        FileChatHistory.new(path, window: 2).messages.map(&.content).should eq(["m8", "m9"])
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "clear vide la mémoire ET le fichier" do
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

    it "concurrence : 2 fibers × 50 ajouts — fichier final valide et complet" do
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

    it "aucun fichier temporaire ne traîne après les mutations" do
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

    it "from_json remplace la conversation en une écriture, intacte si le JSON est invalide" do
      path = file_history_path
      begin
        history = FileChatHistory.new(path)
        history.add_user_message("ancien")

        source = InMemoryChatHistory.new
        source.add_user_message("q")
        source.add_ai_message("r")
        history.from_json(source.to_json)
        FileChatHistory.new(path).messages.map(&.content).should eq(["q", "r"])

        expect_raises(JSON::ParseException) { history.from_json("[{cassé") }
        FileChatHistory.new(path).messages.map(&.content).should eq(["q", "r"])
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "messages retourne une copie : la muter n'altère pas l'historique" do
      path = file_history_path
      begin
        history = FileChatHistory.new(path)
        history.add_user_message("a")
        history.messages << Core::HumanMessage.new("fantôme")
        history.messages.size.should eq(1)
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "add_messages persiste un lot en une fois" do
      path = file_history_path
      begin
        history = FileChatHistory.new(path)
        history.add_messages([Core::HumanMessage.new("a"), Core::AIMessage.new("b")] of Core::Message)
        FileChatHistory.new(path).messages.map(&.content).should eq(["a", "b"])
      ensure
        File.delete(path) if File.exists?(path)
      end
    end

    it "une écriture ratée n'est pas appliquée en mémoire (mémoire = fichier)" do
      # Revue : le message restait en mémoire malgré la PersistenceError —
      # une écriture ultérieure réussie l'aurait persisté quand même.
      dir = File.join(Dir.tempdir, "langchain-fch-dir-#{Random.rand(UInt64::MAX)}")
      Dir.mkdir(dir)
      begin
        history = FileChatHistory.new(File.join(dir, "chat.json"))
        history.add_user_message("a")
        FileUtils.rm_rf(dir) # toute écriture échoue désormais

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

    it "to_json exporte l'historique COMPLET malgré la fenêtre (round-trip sans perte)" do
      # Revue : to_json sérialisait la vue fenêtrée — from_json(to_json)
      # effaçait définitivement le reste du fichier.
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

    it "rejette une fenêtre < 1" do
      expect_raises(ArgumentError, /window doit être au moins égal à 1/) do
        FileChatHistory.new(file_history_path, window: 0)
      end
    end

    it "un agent persiste son contexte entre deux instances (rechargement)" do
      path = file_history_path
      begin
        registry = Core::ToolRegistry.new

        # Tour 1 : historique fichier vierge
        model1 = ScriptedChatModel.new([Core::AIMessage.new("Enchanté Bob !")])
        LangChain::Agents::ToolCallingAgent.new(
          model: model1, tools: registry,
          history: FileChatHistory.new(path)
        ).run("Je m'appelle Bob")

        # « Redémarrage » : nouvelle instance recharge le fichier
        model2 = ScriptedChatModel.new([Core::AIMessage.new("Tu t'appelles Bob.")])
        LangChain::Agents::ToolCallingAgent.new(
          model: model2, tools: registry,
          history: FileChatHistory.new(path)
        ).run("Quel est mon prénom ?")

        # Le tour 2 a vu le contexte du tour 1 via le disque
        model2.calls.first.map(&.content).should contain("Je m'appelle Bob")
        model2.calls.first.map(&.content).should contain("Enchanté Bob !")
      ensure
        File.delete(path) if File.exists?(path)
      end
    end
  end
end
