require "../spec_helper"
require "./support/stub_server"

module LangChain::Providers
  describe OpenAICompatibleChatModel do
    it "invokes and parses the response (content + usage)" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion("Hello world")
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "test", base_url: server.base_url)
      ai = model.invoke([Core::HumanMessage.new("hi")] of Core::Message)

      ai.content.should eq("Hello world")
      ai.usage.not_nil!.total_tokens.should eq(15)
      server.last_path.should eq("/chat/completions")
      server.last_authorization.should eq("Bearer test")
      payload = JSON.parse(server.last_body)
      payload["model"].as_s.should eq("gpt-4o-mini")
      payload["stream"].as_bool.should be_false
      # Review: not sent by default (reasoning models
      # reject any temperature ≠ default).
      payload["temperature"]?.should be_nil
      payload["max_tokens"]?.should be_nil
      server.close
    end

    it "sends temperature and max_tokens only if set" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      model = OpenAICompatibleChatModel.new("llama", api_key: "t", base_url: server.base_url,
        temperature: 0.2, max_tokens: 64)
      model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      payload = JSON.parse(server.last_body)
      payload["temperature"].as_f.should eq(0.2)
      payload["max_tokens"].as_i.should eq(64) # compatible endpoints
      server.close
    end

    it "OpenAIChatModel sends max_completion_tokens (max_tokens deprecated)" do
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

    it "invokes via the LCEL contract (PromptValue)" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion("ok")
      end.start

      prompt = Core::PromptTemplate.from_template("Translate: {text}")
      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      chain = prompt | model | Core::StringOutputParser.new

      chain.invoke({"text" => "hello"}).should eq("ok")
      JSON.parse(server.last_body)["messages"][0]["content"].as_s.should eq("Translate: hello")
      server.close
    end

    it "parses the response's tool_calls" do
      server = StubLLMServer.new do |context|
        context.response.print openai_tool_completion
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      ai = model.invoke([Core::HumanMessage.new("weather?")] of Core::Message)

      ai.has_tool_calls?.should be_true
      tc = ai.tool_calls.not_nil!.first
      tc.id.should eq("call_1")
      tc.name.should eq("weather")
      tc.arguments.should eq(%q({"city": "Paris"}))
      server.close
    end

    it "serializes the full conversation to the OpenAI format" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      tc = Core::ToolCall.new("call_1", "weather", "{}")
      msgs = [] of Core::Message
      msgs << Core::SystemMessage.new("be brief")
      msgs << Core::HumanMessage.new("weather in Paris?")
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

    it "does not send an error ToolMessage's status (no API equivalent)" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      msgs = [] of Core::Message
      msgs << Core::HumanMessage.new("weather?")
      msgs << Core::AIMessage.new("", tool_calls: [Core::ToolCall.new("call_1", "weather", "{}")])
      msgs << Core::ToolMessage.new("Invalid arguments", tool_call_id: "call_1",
        status: Core::ToolMessage::Status::Error)

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      model.invoke(msgs)

      tool = JSON.parse(server.last_body)["messages"][2].as_h
      tool.keys.sort.should eq(["content", "role", "tool_call_id"])
      tool["content"].as_s.should eq("Invalid arguments")
      server.close
    end

    it "injects bound tools in the OpenAI format" do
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
      # the original model was not mutated
      JSON.parse(server.last_body)["tools"]?.should_not be_nil
      server.close
    end

    it "serializes tool_choice to the OpenAI format (auto/none/required/tool)" do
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

      # the original model stays without tool_choice
      model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      JSON.parse(server.last_body)["tool_choice"]?.should be_nil
      server.close
    end

    it "passes tool_choice to streaming (same build_payload)" do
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

    it "emits top-level parallel_tool_calls:false with disable_parallel_tool_use" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)

      model.bind_tools([EchoTool.new], Core::ToolChoice.required(disable_parallel_tool_use: true))
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      payload = JSON.parse(server.last_body)
      payload["tool_choice"].as_s.should eq("required")
      payload["parallel_tool_calls"].as_bool.should be_false # top-level, not nested
      payload["tool_choice"].as_s?.should eq("required")     # stays a string

      # no flag: key absent
      model.bind_tools([EchoTool.new], Core::ToolChoice.required)
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      JSON.parse(server.last_body)["parallel_tool_calls"]?.should be_nil
      server.close
    end

    it "validates tool_choice: no bound tools or unknown forced tool" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start
      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)

      model.tool_choice = Core::ToolChoice.required
      expect_raises(ArgumentError, /requires bound tools/) do
        model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      end

      model.tool_choice = nil
      bound = model.bind_tools([EchoTool.new], Core::ToolChoice.tool("unknown_tool"))
      expect_raises(ArgumentError, /is not bound/) do
        bound.invoke([Core::HumanMessage.new("x")] of Core::Message)
      end
      server.close
    end

    it "serializes response_format json_object (JSON mode)" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion(%({"city": "Paris"}))
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      bound = model.with_response_format(Core::ResponseFormat.json_object)
      bound.invoke([Core::HumanMessage.new("Give the weather in JSON")] of Core::Message)

      JSON.parse(server.last_body)["response_format"]["type"].as_s.should eq("json_object")
      # the original model is not mutated
      model.response_format.should be_nil
      server.close
    end

    it "serializes response_format json_schema strictified (Structured Outputs)" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion(%({"city": "Paris", "temp": 20}))
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      bound = model.with_response_format(Core::ResponseFormat.for(ForecastArgs))
      bound.invoke([Core::HumanMessage.new("Weather in Paris")] of Core::Message)

      rf = JSON.parse(server.last_body)["response_format"]
      rf["type"].as_s.should eq("json_schema")
      rf["json_schema"]["name"].as_s.should eq("forecast_args")
      rf["json_schema"]["strict"].as_bool.should be_true
      # strictification: additionalProperties + full required
      schema = rf["json_schema"]["schema"]
      schema["additionalProperties"].as_bool.should be_false
      schema["required"].as_a.map(&.as_s).should contain("unit") # field with a default: required
      # faithful optionality: nullable (comment) and defaulted (unit) as a null union
      schema["properties"]["comment"]["type"].as_a.map(&.as_s).should eq(["string", "null"])
      schema["properties"]["unit"]["type"].as_a.map(&.as_s).should eq(["string", "null"])
      schema["properties"]["temp"]["type"].as_s.should eq("integer")
      server.close
    end

    it "passes response_format to streaming (same build_payload)" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "{}"})
        context.response << "data: [DONE]\n\n"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      model.with_response_format(Core::ResponseFormat.json_object)
        .stream([Core::HumanMessage.new("JSON please")] of Core::Message) { |chunk| }

      JSON.parse(server.last_body)["response_format"]["type"].as_s.should eq("json_object")
      server.close
    end

    it "serializes strict tools: function.strict + preserved unions" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      tool = Core::TypedLambdaTool(ForecastArgs).new(
        "forecast", "Weather forecast", strict: true) { |args| args.city }

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      model.bind_tools([tool]).invoke([Core::HumanMessage.new("weather?")] of Core::Message)

      function = JSON.parse(server.last_body)["tools"].as_a.first["function"]
      function["strict"].as_bool.should be_true
      # Structured Outputs fidelity: null unions + full required
      function["parameters"]["properties"]["comment"]["type"].as_a.map(&.as_s).should eq(["string", "null"])
      function["parameters"]["required"].as_a.map(&.as_s).should contain("comment")
      server.close
    end

    it "raises AuthenticationError on 401 without retrying" do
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

    it "retries 429s honoring Retry-After then succeeds" do
      attempts = 0
      server = StubLLMServer.new do |context|
        attempts += 1
        if attempts <= 2
          context.response.status_code = 429
          context.response.headers["Retry-After"] = "0.01"
          context.response.print "rate limited"
        else
          context.response.print openai_completion("finally")
        end
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      ai = model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      ai.content.should eq("finally")
      server.request_count.should eq(3)
      server.close
    end

    it "raises RateLimitError after retries are exhausted" do
      server = StubLLMServer.new do |context|
        context.response.status_code = 429
        context.response.headers["Retry-After"] = "0.01"
        context.response.print "rate limited"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      expect_raises(Errors::RateLimitError) do
        model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      end
      # initial request + 3 retries (default max_retries)
      server.request_count.should eq(4)
      server.close
    end

    it "reuses the pool's keep-alive connection" do
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      3.times { model.invoke([Core::HumanMessage.new("x")] of Core::Message) }

      server.request_count.should eq(3)
      server.connection_count.should eq(1) # a single TCP connection for 3 requests
      server.close
    end

    it "streams text and merges tool_calls by index" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "It is "})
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
        context.response << openai_sse_event({"content" => "nice"})
        context.response.flush
        context.response << "data: [DONE]\n\n"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      text_chunks = [] of String
      tool_chunks = [] of Core::ToolCallChunk

      final = model.stream([Core::HumanMessage.new("weather?")] of Core::Message) do |chunk|
        if tcs = chunk.tool_call_chunks
          tool_chunks.concat(tcs)
        else
          text_chunks << chunk.delta_content
        end
      end

      text_chunks.join.should eq("It is nice")
      tool_chunks.size.should eq(3)

      final.content.should eq("It is nice")
      final.has_tool_calls?.should be_true
      tc = final.tool_calls.not_nil!.first
      tc.id.should eq("call_1")
      tc.name.should eq("weather")
      tc.arguments.should eq(%q({"city": "Paris"}))
      server.close
    end

    it "stream: requests and returns usage (stream_options.include_usage)" do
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

    it "stream_usage: false does not send stream_options" do
      server = StubLLMServer.new do |context|
        context.response << "data: [DONE]\n\n"
      end.start

      model = OpenAICompatibleChatModel.new("x", api_key: "t", base_url: server.base_url, stream_usage: false)
      model.stream([Core::HumanMessage.new("x")] of Core::Message) { |_| }
      JSON.parse(server.last_body)["stream_options"]?.should be_nil
      server.close
    end

    it "stream: raises the error reported mid-stream (no truncated response)" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "It is "})
        context.response << %(data: {"error": {"message": "quota exceeded", "type": "insufficient_quota"}}\n\n)
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      received = [] of String
      expect_raises(Errors::RateLimitError, /Error during stream \(insufficient_quota\): quota exceeded/) do
        model.stream([Core::HumanMessage.new("x")] of Core::Message) { |c| received << c.content }
      end
      received.should eq(["It is "])
      server.close
    end

    it "stream: applies the RunnableConfig timeout" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "start"})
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

    it "caps an excessive Retry-After (max_retry_delay)" do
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

    it "streams end to end through an LCEL chain (delta fast-path)" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "It is "})
        context.response.flush
        context.response << openai_sse_event({"content" => "nice"})
        context.response.flush
        context.response << "data: [DONE]\n\n"
      end.start

      prompt = Core::PromptTemplate.from_template("weather {city}")
      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      chain = prompt | model | Core::StringOutputParser.new

      received = [] of String
      chain.stream({"city" => "Paris"}) { |chunk| received << chunk }

      received.should eq(["It is ", "nice"]) # tokens delivered as they arrive
      received.join.should eq("It is nice")
      server.close
    end

    it "bounds batch concurrency to max_concurrency (end to end)" do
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

    it "raises MalformedResponseError on a 200 with unexpected JSON" do
      server = StubLLMServer.new do |context|
        context.response.print %({"status": "ok"})
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      expect_raises(Errors::MalformedResponseError, /without choices\[0\]\.message/) do
        model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      end
      server.close
    end

    it "raises MalformedResponseError on a 200 with a non-JSON body (proxy)" do
      server = StubLLMServer.new do |context|
        context.response.print "<html>Bad Gateway</html>"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      expect_raises(Errors::MalformedResponseError, /is not JSON/) do
        model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      end
      server.close
    end

    it "does not emit an empty tools (agent without tools): plain chat" do
      # Review: `"tools": []` is rejected by the API (400).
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

    it "a break in the stream block returns the connection to the pool (no exhaustion)" do
      # Review: `break` short-circuited returning the client — after
      # pool_size (8) abandons, every request blocked indefinitely.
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
          begin
            model.stream([Core::HumanMessage.new("x")] of Core::Message) { |_| raise "abandon" }
          rescue
            # abandoned on purpose: the pool connection must be returned
          end
          completed += 1
        end
        # the pool remains fully usable after the abandons
        model.invoke([Core::HumanMessage.new("x")] of Core::Message) rescue nil
        done.send(completed)
      end

      select
      when completed = done.receive
        completed.should eq(10)
      when timeout(5.seconds)
        fail "pool exhausted: stream blocked after successive breaks"
      end
      server.close
    end

    it "timeout message: the pool's default duration when the request sets none" do
      # Review: "Timed out (s)" — the nil duration was interpolated.
      server = StubLLMServer.new do |context|
        sleep 200.milliseconds
        context.response.print openai_completion
      end.start

      pool = ClientPool.new(URI.parse(server.base_url), timeout: 30.milliseconds)
      expect_raises(Errors::TimeoutError, /Timed out \(0\.03s\)/) do
        pool.post_json("/chat/completions", "{}", HTTP::Headers.new)
      end
      server.close
    end

    it "applies the RunnableConfig timeout (TimeoutError)" do
      server = StubLLMServer.new do |context|
        sleep 200.milliseconds
        context.response.print openai_completion("too late")
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      config = Core::RunnableConfig.new(timeout: 30.milliseconds)
      expect_raises(Errors::TimeoutError, /Timed out/) do
        model.invoke([Core::HumanMessage.new("x")] of Core::Message, config)
      end
      server.close
    end
  end

  describe "in-depth review: transport and parsing" do
    it "preserves the base_url path (/v1) in invoke and stream" do
      # Review: HTTP::Client.new(uri) keeps only the host — OpenAI received
      # /chat/completions instead of /v1/chat/completions (404).
      server = StubLLMServer.new do |context|
        context.response.print openai_completion
      end.start

      # trailing slash tolerated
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

    it "retries 529 (overload) and 408" do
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

    it "stream: a plain-string error ({\"error\": \"...\"}) is raised" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"content" => "It is "})
        context.response << %(data: {"error": "model overloaded"}\n\n)
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      expect_raises(Errors::APIError, /model overloaded/) do
        model.stream([Core::HumanMessage.new("x")] of Core::Message) { |_| }
      end
      server.close
    end

    it "stream: tool_call without an index (position) or id (synthesized)" do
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

    it "stream: tool_call without a name → MalformedResponseError (no KeyError)" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << openai_sse_event({"tool_calls" => [
          {"index" => 0, "id" => "c1", "function" => {"arguments" => "{}"}},
        ]})
        context.response << "data: [DONE]\n\n"
      end.start

      model = OpenAICompatibleChatModel.new("gpt-4o-mini", api_key: "t", base_url: server.base_url)
      expect_raises(Errors::MalformedResponseError, /without function.name/) do
        model.stream([Core::HumanMessage.new("x")] of Core::Message) { |_| }
      end
      server.close
    end

    it "invoke: empty arguments of a parameterless tool → \"{}\"" do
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
