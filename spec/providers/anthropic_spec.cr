require "../spec_helper"
require "./support/stub_server"

module LangChain::Providers
  describe AnthropicChatModel do
    it "extrait le message système vers le champ dédié" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion("Bonjour !")
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "test", base_url: server.base_url)
      msgs = [] of Core::Message
      msgs << Core::SystemMessage.new("Sois bref.")
      msgs << Core::HumanMessage.new("salut")
      ai = model.invoke(msgs)

      ai.content.should eq("Bonjour !")
      server.last_path.should eq("/v1/messages")
      payload = JSON.parse(server.last_body)
      payload["system"].as_s.should eq("Sois bref.")
      payload["messages"].as_a.size.should eq(1)
      payload["messages"][0]["role"].as_s.should eq("user")
      payload["max_tokens"].as_i.should eq(4096)
      server.close
    end

    it "utilise les en-têtes x-api-key et anthropic-version" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "sk-ant-test", base_url: server.base_url)
      model.invoke([Core::HumanMessage.new("x")] of Core::Message)

      server.last_headers["x-api-key"].should eq("sk-ant-test")
      server.last_headers["anthropic-version"].should eq("2026-10-21")
      server.close
    end

    it "convertit les tool_calls vers des blocs tool_use (input en objet)" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      tc = Core::ToolCall.new("toolu_1", "weather", %q({"city": "Paris"}))
      msgs = [] of Core::Message
      msgs << Core::HumanMessage.new("météo ?")
      msgs << Core::AIMessage.new("je regarde", tool_calls: [tc])
      msgs << Core::ToolMessage.new("20°C", tool_call_id: "toolu_1", name: "weather")

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      model.invoke(msgs)

      sent = JSON.parse(server.last_body)["messages"].as_a
      # assistant : blocs text + tool_use
      assistant = sent[1]
      assistant["role"].as_s.should eq("assistant")
      blocks = assistant["content"].as_a
      blocks[0]["type"].as_s.should eq("text")
      blocks[1]["type"].as_s.should eq("tool_use")
      blocks[1]["input"]["city"].as_s.should eq("Paris") # objet, pas chaîne
      # résultat d'outil : bloc tool_result dans un message user
      result = sent[2]
      result["role"].as_s.should eq("user")
      result["content"][0]["type"].as_s.should eq("tool_result")
      result["content"][0]["tool_use_id"].as_s.should eq("toolu_1")
      result["content"][0]["is_error"]?.should be_nil # succès : champ omis
      server.close
    end

    it "marque is_error: true le tool_result d'un ToolMessage en erreur" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      tc = Core::ToolCall.new("toolu_1", "weather", %q({"ville": "Paris"}))
      msgs = [] of Core::Message
      msgs << Core::HumanMessage.new("météo ?")
      msgs << Core::AIMessage.new("", tool_calls: [tc])
      msgs << Core::ToolMessage.new("Arguments invalides", tool_call_id: "toolu_1",
        name: "weather", status: Core::ToolMessage::Status::Error)

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      model.invoke(msgs)

      block = JSON.parse(server.last_body)["messages"][2]["content"][0]
      block["type"].as_s.should eq("tool_result")
      block["is_error"].as_bool.should be_true
      block["content"].as_s.should eq("Arguments invalides")
      server.close
    end

    it "parse les blocs tool_use de la réponse en ToolCall" do
      response = {
        "content" => [
          {"type" => "text", "text" => "Je vérifie."},
          {"type" => "tool_use", "id" => "toolu_9", "name" => "weather",
           "input" => {"city" => "Lyon"}},
        ],
        "usage" => {"input_tokens" => 12, "output_tokens" => 8},
      }.to_json
      server = StubLLMServer.new do |context|
        context.response.print response
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      ai = model.invoke([Core::HumanMessage.new("météo ?")] of Core::Message)

      ai.content.should eq("Je vérifie.")
      ai.has_tool_calls?.should be_true
      tc = ai.tool_calls.not_nil!.first
      tc.id.should eq("toolu_9")
      tc.name.should eq("weather")
      tc.arguments.should eq(%q({"city":"Lyon"}))
      ai.usage.not_nil!.total_tokens.should eq(20)
      server.close
    end

    it "convertit les schémas d'outils au format Anthropic" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      bound = model.bind_tools([EchoTool.new])
      (Core::PromptTemplate.from_template("{q}") | bound).invoke({"q" => "go"})

      tools = JSON.parse(server.last_body)["tools"].as_a
      tools[0]["name"].as_s.should eq("echo")
      tools[0]["input_schema"]["type"].as_s.should eq("object")
      # outil non strict : pas de drapeau sur le wire
      tools[0]["strict"]?.should be_nil
      server.close
    end

    it "sérialise les outils stricts : drapeau strict + input_schema à omission" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      tool = Core::TypedLambdaTool(ForecastArgs).new(
        "forecast", "Prévisions météo", strict: true) { |args| args.city }

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      model.bind_tools([tool]).invoke([Core::HumanMessage.new("météo ?")] of Core::Message)

      sent = JSON.parse(server.last_body)["tools"].as_a.first
      sent["strict"].as_bool.should be_true
      schema = sent["input_schema"]
      # forme à omission : required partiel (nilable/défaut sortis), sans union
      schema["additionalProperties"].as_bool.should be_false
      schema["required"].as_a.map(&.as_s).should eq(["city", "temp"])
      schema["properties"]["comment"]["type"].as_s.should eq("string")
      server.close
    end

    it "sérialise tool_choice vers le format Anthropic (auto/any/tool)" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)

      model.bind_tools([EchoTool.new], Core::ToolChoice.auto)
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      JSON.parse(server.last_body)["tool_choice"]["type"].as_s.should eq("auto")

      model.bind_tools([EchoTool.new], Core::ToolChoice.required)
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      JSON.parse(server.last_body)["tool_choice"]["type"].as_s.should eq("any")

      model.bind_tools([EchoTool.new], Core::ToolChoice.tool("echo"))
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      forced = JSON.parse(server.last_body)["tool_choice"]
      forced["type"].as_s.should eq("tool")
      forced["name"].as_s.should eq("echo")
      server.close
    end

    it "intègre disable_parallel_tool_use dans l'objet tool_choice (auto et tool)" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)

      model.bind_tools([EchoTool.new], Core::ToolChoice.auto(disable_parallel_tool_use: true))
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      choice = JSON.parse(server.last_body)["tool_choice"]
      choice["type"].as_s.should eq("auto")
      choice["disable_parallel_tool_use"].as_bool.should be_true

      # fusion avec une fonction forcée
      model.bind_tools([EchoTool.new], Core::ToolChoice.tool("echo", disable_parallel_tool_use: true))
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      forced = JSON.parse(server.last_body)["tool_choice"]
      forced["type"].as_s.should eq("tool")
      forced["name"].as_s.should eq("echo")
      forced["disable_parallel_tool_use"].as_bool.should be_true

      # sans flag : champ absent
      model.bind_tools([EchoTool.new], Core::ToolChoice.auto)
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      JSON.parse(server.last_body)["tool_choice"]["disable_parallel_tool_use"]?.should be_nil
      server.close
    end

    it "ToolChoice.none : garde les outils et envoie {type: none}" do
      # Revue : omettre `tools` faisait rejeter (400) toute conversation
      # contenant déjà des blocs tool_use / tool_result.
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      history = [
        Core::HumanMessage.new("x"),
        Core::AIMessage.new("", [Core::ToolCall.new("toolu_1", "echo", %({"text":"a"}))]),
        Core::ToolMessage.new("a", tool_call_id: "toolu_1"),
      ] of Core::Message
      model.bind_tools([EchoTool.new], Core::ToolChoice.none).invoke(history)

      payload = JSON.parse(server.last_body)
      payload["tools"].as_a.size.should eq(1)
      payload["tool_choice"].should eq(JSON.parse(%({"type": "none"})))
      server.close
    end

    it "n'émet pas de tools vide (agent sans outils)" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      model.bind_tools([] of Core::Tool).invoke([Core::HumanMessage.new("x")] of Core::Message)
      JSON.parse(server.last_body)["tools"]?.should be_nil
      server.close
    end

    it "valide tool_choice Anthropic : sans outils liés ou outil forcé inconnu" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start
      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)

      model.tool_choice = Core::ToolChoice.required
      expect_raises(ArgumentError, /exige des outils liés/) do
        model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      end

      model.tool_choice = nil
      bound = model.bind_tools([EchoTool.new], Core::ToolChoice.tool("inconnu"))
      expect_raises(ArgumentError, /n'est pas lié/) do
        bound.invoke([Core::HumanMessage.new("x")] of Core::Message)
      end
      server.close
    end

    it "stream les text_delta et input_json_delta, et fusionne les tool_calls" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << anthropic_sse_event({"type" => "message_start"})
        context.response << anthropic_sse_event({"type" => "content_block_start", "index" => 0,
                                                 "content_block" => {"type" => "text", "text" => ""}})
        context.response << anthropic_sse_event({"type" => "content_block_delta", "index" => 0,
                                                 "delta" => {"type" => "text_delta", "text" => "Il fait "}})
        context.response.flush
        context.response << anthropic_sse_event({"type" => "content_block_start", "index" => 1,
                                                 "content_block" => {"type" => "tool_use", "id" => "toolu_1",
                                                                     "name" => "weather"}})
        context.response << anthropic_sse_event({"type" => "content_block_delta", "index" => 1,
                                                 "delta" => {"type" => "input_json_delta", "partial_json" => %q({"city)}})
        context.response.flush
        context.response << anthropic_sse_event({"type" => "content_block_delta", "index" => 1,
                                                 "delta" => {"type" => "input_json_delta", "partial_json" => %q(": "Paris"})}})
        context.response << anthropic_sse_event({"type" => "content_block_delta", "index" => 0,
                                                 "delta" => {"type" => "text_delta", "text" => "beau"}})
        context.response << anthropic_sse_event({"type" => "message_stop"})
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      text_chunks = [] of String
      tool_chunks = [] of Core::ToolCallChunk

      final = model.stream([Core::HumanMessage.new("météo ?")] of Core::Message) do |chunk|
        if tcs = chunk.tool_call_chunks
          tool_chunks.concat(tcs)
        else
          text_chunks << chunk.delta_content
        end
      end

      text_chunks.join.should eq("Il fait beau")
      final.content.should eq("Il fait beau")
      final.has_tool_calls?.should be_true
      tc = final.tool_calls.not_nil!.first
      tc.id.should eq("toolu_1")
      tc.name.should eq("weather")
      tc.arguments.should eq(%q({"city": "Paris"}))
      # le fragment initial porte id + name (utile aux consommateurs)
      first_tool_chunk = tool_chunks.first
      first_tool_chunk.id.should eq("toolu_1")
      first_tool_chunk.name.should eq("weather")
      server.close
    end

    it "stream : lève l'événement error en cours de flux (overloaded_error → 529)" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << anthropic_sse_event({"type" => "content_block_delta", "index" => 0,
                                                 "delta" => {"type" => "text_delta", "text" => "Il fait "}})
        context.response << anthropic_sse_event({"type"  => "error",
                                                 "error" => {"type" => "overloaded_error", "message" => "Overloaded"}})
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      received = [] of String
      error = expect_raises(Errors::APIError, /overloaded_error.*Overloaded/) do
        model.stream([Core::HumanMessage.new("x")] of Core::Message) { |c| received << c.content }
      end
      error.status_code.should eq(529)
      received.should eq(["Il fait "]) # deltas livrés avant l'erreur
      server.close
    end

    it "stream : restitue l'usage (message_start + message_delta)" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << anthropic_sse_event({"type"    => "message_start",
                                                 "message" => {"usage" => {"input_tokens" => 12, "output_tokens" => 1}}})
        context.response << anthropic_sse_event({"type" => "content_block_delta", "index" => 0,
                                                 "delta" => {"type" => "text_delta", "text" => "ok"}})
        context.response << anthropic_sse_event({"type" => "message_delta", "delta" => {"stop_reason" => "end_turn"},
                                                 "usage" => {"output_tokens" => 6}})
        context.response << anthropic_sse_event({"type" => "message_stop"})
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      usage = model.stream([Core::HumanMessage.new("x")] of Core::Message) { |_| }.usage.not_nil!
      usage.prompt_tokens.should eq(12)
      usage.completion_tokens.should eq(6)
      usage.total_tokens.should eq(18)
      server.close
    end

    it "lève AuthenticationError sur 401" do
      server = StubLLMServer.new do |context|
        context.response.status_code = 401
        context.response.print "invalid x-api-key"
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "bad", base_url: server.base_url)
      expect_raises(Errors::AuthenticationError) do
        model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      end
      server.close
    end

    it "regroupe les tool_result consécutifs dans un SEUL message user (appels parallèles)" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      tc1 = Core::ToolCall.new("toolu_1", "weather", %q({"city": "Paris"}))
      tc2 = Core::ToolCall.new("toolu_2", "time", "{}")
      msgs = [] of Core::Message
      msgs << Core::HumanMessage.new("météo et heure ?")
      msgs << Core::AIMessage.new("", tool_calls: [tc1, tc2])
      msgs << Core::ToolMessage.new("20°C", tool_call_id: "toolu_1", name: "weather")
      msgs << Core::ToolMessage.new("14h", tool_call_id: "toolu_2", name: "time")

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      model.invoke(msgs)

      sent = JSON.parse(server.last_body)["messages"].as_a
      sent.size.should eq(3) # user, assistant(2 tool_use), user(2 tool_result)
      grouped = sent[2]
      grouped["role"].as_s.should eq("user")
      grouped["content"].as_a.size.should eq(2)
      grouped["content"][0]["type"].as_s.should eq("tool_result")
      grouped["content"][0]["tool_use_id"].as_s.should eq("toolu_1")
      grouped["content"][1]["tool_use_id"].as_s.should eq("toolu_2")
      server.close
    end

    it "sérialise response_format vers output_config.format (schéma strictifié)" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion(%({"city": "Paris"}))
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      bound = model.with_response_format(Core::ResponseFormat.for(ForecastArgs))
      bound.invoke([Core::HumanMessage.new("Météo Paris")] of Core::Message)

      output = JSON.parse(server.last_body)["output_config"]["format"]
      output["type"].as_s.should eq("json_schema")
      schema = output["schema"]
      schema["additionalProperties"].as_bool.should be_false
      schema["required"].as_a.map(&.as_s).should contain("temp")
      # le modèle d'origine n'est pas muté
      model.response_format.should be_nil
      server.close
    end

    it "rejette ResponseFormat.json_object (pas d'équivalent Anthropic)" do
      server = StubLLMServer.new { |context| }.start
      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)

      expect_raises(ArgumentError, /pas de JSON mode générique/) do
        model.with_response_format(Core::ResponseFormat.json_object)
      end
      expect_raises(ArgumentError, /pas de JSON mode générique/) do
        model.response_format = Core::ResponseFormat.json_object
      end
      server.close
    end

    it "lève MalformedResponseError sur un 200 avec corps inattendu" do
      server = StubLLMServer.new do |context|
        context.response.print %({"status": "ok"})
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      expect_raises(Errors::MalformedResponseError, /sans tableau content/) do
        model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      end
      server.close
    end
  end

  describe "revue approfondie" do
    it "préfixe /v1/messages du chemin de base_url (proxy)" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url("/proxy/anthropic"))
      model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      server.last_path.should eq("/proxy/anthropic/v1/messages")
      server.close
    end

    it "omet un AIMessage vide (bloc texte vide rejeté par l'API)" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      model.invoke([
        Core::HumanMessage.new("a"),
        Core::AIMessage.new(""),
        Core::HumanMessage.new("b"),
      ] of Core::Message)

      messages = JSON.parse(server.last_body)["messages"].as_a
      messages.map(&.["role"].as_s).should eq(["user", "user"])
      messages.flat_map(&.["content"].as_a).none? { |block| block["text"]?.try(&.as_s) == "" }.should be_true
      server.close
    end
  end
end
