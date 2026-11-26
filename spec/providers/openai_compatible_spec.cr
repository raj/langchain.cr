require "../spec_helper"
require "./support/stub_server"

module LangChain::Providers
  describe OpenAICompatibleChatModel do
    it "invoque et parse la réponse (contenu + usage)" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion("Bonjour le monde")
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "test", base_url: server.base_url)
      ai = model.invoke([Core::HumanMessage.new("salut")] of Core::Message)

      ai.content.should eq("Bonjour le monde")
      ai.usage.not_nil!.total_tokens.should eq(15)
      server.last_path.should eq("/chat/completions")
      server.last_authorization.should eq("Bearer test")
      payload = JSON.parse(server.last_body)
      payload["model"].as_s.should eq("gpt-4o-mini")
      payload["stream"].as_bool.should be_false
      # Revue : non envoyée par défaut (les modèles de raisonnement
      # rejettent toute température ≠ défaut).
      payload["temperature"]?.should be_nil
      payload["max_tokens"]?.should be_nil
      server.close
    end

    it "n'envoie temperature et max_tokens que s'ils sont définis" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      model = OpenAICompatibleChatModel.new("llama", api_key: "t", base_url: server.base_url,
        temperature: 0.2, max_tokens: 64)
      model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      payload = JSON.parse(server.last_body)
      payload["temperature"].as_f.should eq(0.2)
      payload["max_tokens"].as_i.should eq(64) # endpoints compatibles
      server.close
    end

    it "OpenAIChatModel envoie max_completion_tokens (max_tokens déprécié)" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      model = OpenAIChatModel.new("gpt-5", api_key: "t", base_url: server.base_url, max_tokens: 128)
      model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      payload = JSON.parse(server.last_body)
      payload["max_completion_tokens"].as_i.should eq(128)
      payload["max_tokens"]?.should be_nil
      server.close
    end

    it "invoque via le contrat LCEL (PromptValue)" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion("ok")
      end.start

      prompt = Core::PromptTemplate.from_template("Traduis : {texte}")
      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      chain = prompt | model | Core::StringOutputParser.new

      chain.invoke({"texte" => "hello"}).should eq("ok")
      JSON.parse(server.last_body)["messages"][0]["content"].as_s.should eq("Traduis : hello")
      server.close
    end

    it "parse les tool_calls de la réponse" do
      server = StubLLMServer.new do |context|
        context.response.print openai_tool_completion
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      ai = model.invoke([Core::HumanMessage.new("météo ?")] of Core::Message)

      ai.has_tool_calls?.should be_true
      tc = ai.tool_calls.not_nil!.first
      tc.id.should eq("call_1")
      tc.name.should eq("weather")
      tc.arguments.should eq(%q({"city": "Paris"}))
      server.close
    end

    it "sérialise la conversation complète vers le format OpenAI" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      tc = Core::ToolCall.new("call_1", "weather", "{}")
      msgs = [] of Core::Message
      msgs << Core::SystemMessage.new("sois bref")
      msgs << Core::HumanMessage.new("météo Paris ?")
      msgs << Core::AIMessage.new("", tool_calls: [tc])
      msgs << Core::ToolMessage.new("20°C", tool_call_id: "call_1", name: "weather")

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      model.invoke(msgs)

      sent = JSON.parse(server.last_body)["messages"].as_a
      sent[0]["role"].as_s.should eq("system")
      sent[1]["role"].as_s.should eq("user")
      sent[2]["tool_calls"][0]["id"].as_s.should eq("call_1")
      sent[3]["role"].as_s.should eq("tool")
      sent[3]["tool_call_id"].as_s.should eq("call_1")
      server.close
    end

    it "n'envoie pas le status d'un ToolMessage en erreur (aucun équivalent API)" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      msgs = [] of Core::Message
      msgs << Core::HumanMessage.new("météo ?")
      msgs << Core::AIMessage.new("", tool_calls: [Core::ToolCall.new("call_1", "weather", "{}")])
      msgs << Core::ToolMessage.new("Arguments invalides", tool_call_id: "call_1",
        status: Core::ToolMessage::Status::Error)

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      model.invoke(msgs)

      tool = JSON.parse(server.last_body)["messages"][2].as_h
      tool.keys.sort.should eq(["content", "role", "tool_call_id"])
      tool["content"].as_s.should eq("Arguments invalides")
      server.close
    end

    it "injecte les outils liés au format OpenAI" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      bound = model.bind_tools([EchoTool.new])
      bound.should_not be(model)

      prompt = Core::PromptTemplate.from_template("{q}")
      (prompt | bound).invoke({"q" => "go"})

      tools = JSON.parse(server.last_body)["tools"].as_a
      tools[0]["type"].as_s.should eq("function")
      tools[0]["function"]["name"].as_s.should eq("echo")
      tools[0]["function"]["parameters"]["type"].as_s.should eq("object")
      # le modèle d'origine n'a pas été muté
      JSON.parse(server.last_body)["tools"]?.should_not be_nil
      server.close
    end

    it "sérialise tool_choice vers le format OpenAI (auto/none/required/tool)" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)

      model.bind_tools([EchoTool.new], Core::ToolChoice.auto)
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      JSON.parse(server.last_body)["tool_choice"].as_s.should eq("auto")

      model.bind_tools([EchoTool.new], Core::ToolChoice.none)
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      JSON.parse(server.last_body)["tool_choice"].as_s.should eq("none")

      model.bind_tools([EchoTool.new], Core::ToolChoice.required)
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      JSON.parse(server.last_body)["tool_choice"].as_s.should eq("required")

      model.bind_tools([EchoTool.new], Core::ToolChoice.tool("echo"))
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      forced = JSON.parse(server.last_body)["tool_choice"]
      forced["type"].as_s.should eq("function")
      forced["function"]["name"].as_s.should eq("echo")

      # le modèle d'origine reste sans tool_choice
      model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      JSON.parse(server.last_body)["tool_choice"]?.should be_nil
      server.close
    end

    it "transmet tool_choice au streaming (même build_payload)" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "ok"})
        context.response << "data: [DONE]\n\n"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      model.bind_tools([EchoTool.new], Core::ToolChoice.required)
        .stream([Core::HumanMessage.new("x")] of Core::Message) { |chunk| }

      JSON.parse(server.last_body)["tool_choice"].as_s.should eq("required")
      server.close
    end

    it "émet parallel_tool_calls:false top-level avec disable_parallel_tool_use" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)

      model.bind_tools([EchoTool.new], Core::ToolChoice.required(disable_parallel_tool_use: true))
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      payload = JSON.parse(server.last_body)
      payload["tool_choice"].as_s.should eq("required")
      payload["parallel_tool_calls"].as_bool.should be_false # top-level, pas imbriqué
      payload["tool_choice"].as_s?.should eq("required")     # reste une chaîne

      # sans flag : clé absente
      model.bind_tools([EchoTool.new], Core::ToolChoice.required)
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      JSON.parse(server.last_body)["parallel_tool_calls"]?.should be_nil
      server.close
    end

    it "valide tool_choice : sans outils liés ou outil forcé inconnu" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start
      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)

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

    it "sérialise response_format json_object (JSON mode)" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion(%({"city": "Paris"}))
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      bound = model.with_response_format(Core::ResponseFormat.json_object)
      bound.invoke([Core::HumanMessage.new("Donne la météo en JSON")] of Core::Message)

      JSON.parse(server.last_body)["response_format"]["type"].as_s.should eq("json_object")
      # le modèle d'origine n'est pas muté
      model.response_format.should be_nil
      server.close
    end

    it "sérialise response_format json_schema strictifié (Structured Outputs)" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion(%({"city": "Paris", "temp": 20}))
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      bound = model.with_response_format(Core::ResponseFormat.for(ForecastArgs))
      bound.invoke([Core::HumanMessage.new("Météo Paris")] of Core::Message)

      rf = JSON.parse(server.last_body)["response_format"]
      rf["type"].as_s.should eq("json_schema")
      rf["json_schema"]["name"].as_s.should eq("forecast_args")
      rf["json_schema"]["strict"].as_bool.should be_true
      # strictification : additionalProperties + required complet
      schema = rf["json_schema"]["schema"]
      schema["additionalProperties"].as_bool.should be_false
      schema["required"].as_a.map(&.as_s).should contain("unit") # champ à défaut : requis
      # optionnalité fidèle : nilable (comment) et défaut (unit) en union null
      schema["properties"]["comment"]["type"].as_a.map(&.as_s).should eq(["string", "null"])
      schema["properties"]["unit"]["type"].as_a.map(&.as_s).should eq(["string", "null"])
      schema["properties"]["temp"]["type"].as_s.should eq("integer")
      server.close
    end

    it "transmet response_format au streaming (même build_payload)" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "{}"})
        context.response << "data: [DONE]\n\n"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      model.with_response_format(Core::ResponseFormat.json_object)
        .stream([Core::HumanMessage.new("JSON svp")] of Core::Message) { |chunk| }

      JSON.parse(server.last_body)["response_format"]["type"].as_s.should eq("json_object")
      server.close
    end

    it "sérialise les outils stricts : function.strict + unions préservées" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      tool = Core::TypedLambdaTool(ForecastArgs).new(
        "forecast", "Prévisions météo", strict: true) { |args| args.city }

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      model.bind_tools([tool]).invoke([Core::HumanMessage.new("météo ?")] of Core::Message)

      function = JSON.parse(server.last_body)["tools"].as_a.first["function"]
      function["strict"].as_bool.should be_true
      # fidélité Structured Outputs : unions null + required complet
      function["parameters"]["properties"]["comment"]["type"].as_a.map(&.as_s).should eq(["string", "null"])
      function["parameters"]["required"].as_a.map(&.as_s).should contain("comment")
      server.close
    end

    it "lève AuthenticationError sur 401 sans retry" do
      server = StubLLMServer.new do |context|
        context.response.status_code = 401
        context.response.print "unauthorized"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "bad", base_url: server.base_url)
      expect_raises(Errors::AuthenticationError) do
        model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      end
      server.request_count.should eq(1)
      server.close
    end

    it "retente les 429 en respectant Retry-After puis réussit" do
      attempts = 0
      server = StubLLMServer.new do |context|
        attempts += 1
        if attempts <= 2
          context.response.status_code = 429
          context.response.headers["Retry-After"] = "0.01"
          context.response.print "rate limited"
        else
          context.response.print openai_completion("enfin")
        end
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      ai = model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      ai.content.should eq("enfin")
      server.request_count.should eq(3)
      server.close
    end

    it "lève RateLimitError après épuisement des retries" do
      server = StubLLMServer.new do |context|
        context.response.status_code = 429
        context.response.headers["Retry-After"] = "0.01"
        context.response.print "rate limited"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      expect_raises(Errors::RateLimitError) do
        model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      end
      # requête initiale + 3 retries (max_retries par défaut)
      server.request_count.should eq(4)
      server.close
    end

    it "réutilise la connexion keep-alive du pool" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      3.times { model.invoke([Core::HumanMessage.new("x")] of Core::Message) }

      server.request_count.should eq(3)
      server.connection_count.should eq(1) # une seule connexion TCP pour 3 requêtes
      server.close
    end

    it "stream le texte et fusionne les tool_calls par index" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "Il fait "})
        context.response.flush
        context.response << openai_sse_event({"tool_calls" => [
          {"index" => 0, "id" => "call_1", "type" => "function",
           "function" => {"name" => "weather", "arguments" => ""}},
        ]})
        context.response.flush
        context.response << openai_sse_event({"tool_calls" => [
          {"index" => 0, "function" => {"arguments" => %q({"city)}},
        ]})
        context.response.flush
        context.response << openai_sse_event({"tool_calls" => [
          {"index" => 0, "function" => {"arguments" => %q(": "Paris"})}},
        ]})
        context.response.flush
        context.response << openai_sse_event({"content" => "beau"})
        context.response.flush
        context.response << "data: [DONE]\n\n"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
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
      tool_chunks.size.should eq(3)

      final.content.should eq("Il fait beau")
      final.has_tool_calls?.should be_true
      tc = final.tool_calls.not_nil!.first
      tc.id.should eq("call_1")
      tc.name.should eq("weather")
      tc.arguments.should eq(%q({"city": "Paris"}))
      server.close
    end

    it "stream : demande et restitue l'usage (stream_options.include_usage)" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "ok"})
        context.response << "data: #{({"choices" => [] of String,
                                       "usage"   => {"prompt_tokens" => 7, "completion_tokens" => 2, "total_tokens" => 9}}).to_json}\n\n"
        context.response << "data: [DONE]\n\n"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      final = model.stream([Core::HumanMessage.new("x")] of Core::Message) { |_| }
      final.content.should eq("ok")
      final.usage.not_nil!.total_tokens.should eq(9)
      JSON.parse(server.last_body)["stream_options"]["include_usage"].as_bool.should be_true
      server.close
    end

    it "stream_usage: false n'envoie pas stream_options" do
      server = StubLLMServer.new do |context|
        context.response << "data: [DONE]\n\n"
      end.start

      model = OpenAICompatibleChatModel.new("x", api_key: "t", base_url: server.base_url, stream_usage: false)
      model.stream([Core::HumanMessage.new("x")] of Core::Message) { |_| }
      JSON.parse(server.last_body)["stream_options"]?.should be_nil
      server.close
    end

    it "stream : lève l'erreur signalée en cours de flux (pas de réponse tronquée)" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "Il fait "})
        context.response << %(data: {"error": {"message": "quota dépassé", "type": "insufficient_quota"}}\n\n)
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      received = [] of String
      expect_raises(Errors::RateLimitError, /en cours de flux \(insufficient_quota\) : quota dépassé/) do
        model.stream([Core::HumanMessage.new("x")] of Core::Message) { |c| received << c.content }
      end
      received.should eq(["Il fait "])
      server.close
    end

    it "stream : applique le timeout de RunnableConfig" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "début"})
        context.response.flush
        sleep 200.milliseconds
        context.response << "data: [DONE]\n\n"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      config = Core::RunnableConfig.new(timeout: 30.milliseconds)
      expect_raises(Errors::TimeoutError, /stream/) do
        model.stream([Core::HumanMessage.new("x")] of Core::Message, config) { |_| }
      end
      server.close
    end

    it "plafonne un Retry-After démesuré (max_retry_delay)" do
      attempts = 0
      server = StubLLMServer.new do |context|
        attempts += 1
        if attempts == 1
          context.response.status_code = 503
          context.response.headers["Retry-After"] = "3600"
          context.response.print "maintenance"
        else
          context.response.print openai_completion("ok")
        end
      end.start

      pool = ClientPool.new(URI.parse(server.base_url), max_retry_delay: 10.milliseconds)
      started = Time.monotonic
      pool.post_json("/chat/completions", "{}", HTTP::Headers.new).status_code.should eq(200)
      (Time.monotonic - started).should be < 1.second
      server.request_count.should eq(2)
      server.close
    end

    it "stream de bout en bout à travers une chaîne LCEL (fast-path delta)" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "Il fait "})
        context.response.flush
        context.response << openai_sse_event({"content" => "beau"})
        context.response.flush
        context.response << "data: [DONE]\n\n"
      end.start

      prompt = Core::PromptTemplate.from_template("météo {ville}")
      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      chain = prompt | model | Core::StringOutputParser.new

      received = [] of String
      chain.stream({"ville" => "Paris"}) { |chunk| received << chunk }

      received.should eq(["Il fait ", "beau"]) # tokens livrés au fil de l'eau
      received.join.should eq("Il fait beau")
      server.close
    end

    it "borne la concurrence de batch à max_concurrency (bout en bout)" do
      current = 0
      peak = 0
      server = StubLLMServer.new do |context|
        current += 1
        peak = current if current > peak
        sleep 30.milliseconds
        current -= 1
        context.response.print openai_completion("ok")
      end.start

      prompt = Core::PromptTemplate.from_template("q{n}")
      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      chain = prompt | model | Core::StringOutputParser.new
      inputs = (1..10).map { |n| {"n" => n.to_s} of String => String }

      results = chain.batch(inputs, Core::RunnableConfig.new(max_concurrency: 2))
      results.should eq(["ok"] * 10)
      peak.should be <= 2
      server.close
    end

    it "lève MalformedResponseError sur un 200 avec JSON inattendu" do
      server = StubLLMServer.new do |context|
        context.response.print %({"status": "ok"})
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      expect_raises(Errors::MalformedResponseError, /sans choices\[0\]\.message/) do
        model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      end
      server.close
    end

    it "lève MalformedResponseError sur un 200 avec corps non-JSON (proxy)" do
      server = StubLLMServer.new do |context|
        context.response.print "<html>Bad Gateway</html>"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      expect_raises(Errors::MalformedResponseError, /non JSON/) do
        model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      end
      server.close
    end

    it "n'émet pas tools vide (agent sans outils) : chat simple" do
      # Revue : `"tools": []` est rejeté par l'API (400).
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      model.bind_tools([] of Core::Tool).invoke([Core::HumanMessage.new("x")] of Core::Message)
      payload = JSON.parse(server.last_body)
      payload["tools"]?.should be_nil
      payload["tool_choice"]?.should be_nil
      server.close
    end

    it "un break dans le bloc de stream rend la connexion au pool (pas d'épuisement)" do
      # Revue : `break` court-circuitait la restitution du client — après
      # pool_size (8) abandons, toute requête bloquait indéfiniment.
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "a"})
        context.response << openai_sse_event({"content" => "b"})
        context.response << "data: [DONE]\n\n"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      done = Channel(Int32).new
      spawn do
        completed = 0
        10.times do
          model.stream([Core::HumanMessage.new("x")] of Core::Message) { |_| break }
          completed += 1
        end
        # le pool reste pleinement utilisable après les abandons
        model.invoke([Core::HumanMessage.new("x")] of Core::Message) rescue nil
        done.send(completed)
      end

      select
      when completed = done.receive
        completed.should eq(10)
      when timeout(5.seconds)
        fail "pool épuisé : stream bloqué après des break successifs"
      end
      server.close
    end

    it "message de timeout : durée par défaut du pool quand la requête n'en fixe pas" do
      # Revue : « Délai dépassé (s) » — la durée nil était interpolée.
      server = StubLLMServer.new do |context|
        sleep 200.milliseconds
        context.response.print openai_completion
      end.start

      pool = ClientPool.new(URI.parse(server.base_url), timeout: 30.milliseconds)
      expect_raises(Errors::TimeoutError, /Délai dépassé \(0\.03s\)/) do
        pool.post_json("/chat/completions", "{}", HTTP::Headers.new)
      end
      server.close
    end

    it "applique le timeout de RunnableConfig (TimeoutError)" do
      server = StubLLMServer.new do |context|
        sleep 200.milliseconds
        context.response.print openai_completion("trop tard")
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      config = Core::RunnableConfig.new(timeout: 30.milliseconds)
      expect_raises(Errors::TimeoutError, /Délai dépassé/) do
        model.invoke([Core::HumanMessage.new("x")] of Core::Message, config)
      end
      server.close
    end
  end

  describe "revue approfondie : transport et parsing" do
    it "conserve le chemin de base_url (/v1) en invoke et en stream" do
      # Revue : HTTP::Client.new(uri) ne garde que l'hôte — OpenAI recevait
      # /chat/completions au lieu de /v1/chat/completions (404).
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      # slash final toléré
      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url("/v1/"))
      model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      server.last_path.should eq("/v1/chat/completions")
      server.close

      stream_server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "ok"})
        context.response << "data: [DONE]\n\n"
      end.start
      streaming = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: stream_server.base_url("/api/v1"))
      streaming.stream([Core::HumanMessage.new("x")] of Core::Message) { |_| }
      stream_server.last_path.should eq("/api/v1/chat/completions")
      stream_server.close
    end

    it "retente les 529 (surcharge) et 408" do
      attempts = 0
      server = StubLLMServer.new do |context|
        attempts += 1
        case attempts
        when 1 then context.response.status_code = 529
        when 2 then context.response.status_code = 408
        else        context.response.print openai_completion("ok")
        end
      end.start

      pool = ClientPool.new(URI.parse(server.base_url), max_retry_delay: 5.milliseconds)
      pool.post_json("/chat/completions", "{}", HTTP::Headers.new).status_code.should eq(200)
      server.request_count.should eq(3)
      server.close
    end

    it "stream : une erreur en simple chaîne ({\"error\": \"...\"}) est levée" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "Il fait "})
        context.response << %(data: {"error": "model overloaded"}\n\n)
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      expect_raises(Errors::APIError, /model overloaded/) do
        model.stream([Core::HumanMessage.new("x")] of Core::Message) { |_| }
      end
      server.close
    end

    it "stream : tool_call sans index (position) ni id (synthétisé)" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"tool_calls" => [
          {"function" => {"name" => "weather", "arguments" => %q({"city": "Lyon"})}},
        ]})
        context.response << "data: [DONE]\n\n"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      final = model.stream([Core::HumanMessage.new("x")] of Core::Message) { |_| }
      tc = final.tool_calls.not_nil!.first
      tc.id.should eq("call_0")
      tc.name.should eq("weather")
      tc.arguments.should eq(%q({"city": "Lyon"}))
      server.close
    end

    it "stream : tool_call sans nom → MalformedResponseError (pas de KeyError)" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"tool_calls" => [
          {"index" => 0, "id" => "c1", "function" => {"arguments" => "{}"}},
        ]})
        context.response << "data: [DONE]\n\n"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      expect_raises(Errors::MalformedResponseError, /sans function.name/) do
        model.stream([Core::HumanMessage.new("x")] of Core::Message) { |_| }
      end
      server.close
    end

    it "invoke : arguments vides d'un outil sans paramètre → \"{}\"" do
      server = StubLLMServer.new do |context|
        context.response.print({
          "choices" => [{"message" => {"role" => "assistant", "content" => nil, "tool_calls" => [
            {"id" => "c1", "type" => "function", "function" => {"name" => "now", "arguments" => ""}},
          ]}}],
        }.to_json)
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      message = model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      message.tool_calls.not_nil!.first.arguments.should eq("{}")
      server.close
    end
  end
end
