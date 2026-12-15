require "../spec_helper"
require "./support/stub_server"

module LangChain::Providers
  describe AnthropicChatModel do
    it "extracts the system message into the dedicated field" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion("Hello!")
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "test", base_url: server.base_url)
      msgs = [] of Core::Message
      msgs << Core::SystemMessage.new("Be brief.")
      msgs << Core::HumanMessage.new("hi")
      ai = model.invoke(msgs)

      ai.content.should eq("Hello!")
      server.last_path.should eq("/v1/messages")
      payload = JSON.parse(server.last_body)
      payload["system"].as_s.should eq("Be brief.")
      payload["messages"].as_a.size.should eq(1)
      payload["messages"][0]["role"].as_s.should eq("user")
      payload["max_tokens"].as_i.should eq(4096)
      server.close
    end

    it "uses the x-api-key and anthropic-version headers" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "sk-ant-test", base_url: server.base_url)
      model.invoke([Core::HumanMessage.new("x")] of Core::Message)

      server.last_headers["x-api-key"].should eq("sk-ant-test")
      server.last_headers["anthropic-version"].should eq("2026-10-21")
      server.close
    end

    it "converts tool_calls to tool_use blocks (input as an object)" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      tc = Core::ToolCall.new("toolu_1", "weather", %q({"city": "Paris"}))
      msgs = [] of Core::Message
      msgs << Core::HumanMessage.new("weather?")
      msgs << Core::AIMessage.new("let me check", tool_calls: [tc])
      msgs << Core::ToolMessage.new("20°C", tool_call_id: "toolu_1", name: "weather")

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      model.invoke(msgs)

      sent = JSON.parse(server.last_body)["messages"].as_a
      # assistant: text + tool_use blocks
      assistant = sent[1]
      assistant["role"].as_s.should eq("assistant")
      blocks = assistant["content"].as_a
      blocks[0]["type"].as_s.should eq("text")
      blocks[1]["type"].as_s.should eq("tool_use")
      blocks[1]["input"]["city"].as_s.should eq("Paris") # object, not a string
      # tool result: tool_result block in a user message
      result = sent[2]
      result["role"].as_s.should eq("user")
      result["content"][0]["type"].as_s.should eq("tool_result")
      result["content"][0]["tool_use_id"].as_s.should eq("toolu_1")
      result["content"][0]["is_error"]?.should be_nil # success: field omitted
      server.close
    end

    it "marks is_error: true on the tool_result of an error ToolMessage" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      tc = Core::ToolCall.new("toolu_1", "weather", %q({"town": "Paris"}))
      msgs = [] of Core::Message
      msgs << Core::HumanMessage.new("weather?")
      msgs << Core::AIMessage.new("", tool_calls: [tc])
      msgs << Core::ToolMessage.new("Invalid arguments", tool_call_id: "toolu_1",
        name: "weather", status: Core::ToolMessage::Status::Error)

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      model.invoke(msgs)

      block = JSON.parse(server.last_body)["messages"][2]["content"][0]
      block["type"].as_s.should eq("tool_result")
      block["is_error"].as_bool.should be_true
      block["content"].as_s.should eq("Invalid arguments")
      server.close
    end

    it "parses the response's tool_use blocks into a ToolCall" do
      response = {
        "content" => [
          {"type" => "text", "text" => "Let me check."},
          {"type" => "tool_use", "id" => "toolu_9", "name" => "weather",
           "input" => {"city" => "Lyon"}},
        ],
        "usage" => {"input_tokens" => 12, "output_tokens" => 8},
      }.to_json
      server = StubLLMServer.new do |context|
        context.response.print response
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      ai = model.invoke([Core::HumanMessage.new("weather?")] of Core::Message)

      ai.content.should eq("Let me check.")
      ai.has_tool_calls?.should be_true
      tc = ai.tool_calls.not_nil!.first
      tc.id.should eq("toolu_9")
      tc.name.should eq("weather")
      tc.arguments.should eq(%q({"city":"Lyon"}))
      ai.usage.not_nil!.total_tokens.should eq(20)
      server.close
    end

    it "converts tool schemas to the Anthropic format" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      bound = model.bind_tools([EchoTool.new])
      (Core::PromptTemplate.from_template("{q}") | bound).invoke({"q" => "go"})

      tools = JSON.parse(server.last_body)["tools"].as_a
      tools[0]["name"].as_s.should eq("echo")
      tools[0]["input_schema"]["type"].as_s.should eq("object")
      # non-strict tool: no flag on the wire
      tools[0]["strict"]?.should be_nil
      server.close
    end

    it "serializes strict tools: strict flag + omission-style input_schema" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      tool = Core::TypedLambdaTool(ForecastArgs).new(
        "forecast", "Weather forecast", strict: true) { |args| args.city }

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      model.bind_tools([tool]).invoke([Core::HumanMessage.new("weather?")] of Core::Message)

      sent = JSON.parse(server.last_body)["tools"].as_a.first
      sent["strict"].as_bool.should be_true
      schema = sent["input_schema"]
      # omission style: partial required (nullable/defaulted ones dropped), no union
      schema["additionalProperties"].as_bool.should be_false
      schema["required"].as_a.map(&.as_s).should eq(["city", "temp"])
      schema["properties"]["comment"]["type"].as_s.should eq("string")
      server.close
    end

    it "serializes tool_choice to the Anthropic format (auto/any/tool)" do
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

    it "embeds disable_parallel_tool_use in the tool_choice object (auto and tool)" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)

      model.bind_tools([EchoTool.new], Core::ToolChoice.auto(disable_parallel_tool_use: true))
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      choice = JSON.parse(server.last_body)["tool_choice"]
      choice["type"].as_s.should eq("auto")
      choice["disable_parallel_tool_use"].as_bool.should be_true

      # merged with a forced function
      model.bind_tools([EchoTool.new], Core::ToolChoice.tool("echo", disable_parallel_tool_use: true))
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      forced = JSON.parse(server.last_body)["tool_choice"]
      forced["type"].as_s.should eq("tool")
      forced["name"].as_s.should eq("echo")
      forced["disable_parallel_tool_use"].as_bool.should be_true

      # no flag: field absent
      model.bind_tools([EchoTool.new], Core::ToolChoice.auto)
        .invoke([Core::HumanMessage.new("x")] of Core::Message)
      JSON.parse(server.last_body)["tool_choice"]["disable_parallel_tool_use"]?.should be_nil
      server.close
    end

    it "ToolChoice.none: keeps the tools and sends {type: none}" do
      # Review: omitting `tools` caused a rejection (400) of any conversation
      # already containing tool_use / tool_result blocks.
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

    it "does not emit an empty tools (agent without tools)" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      model.bind_tools([] of Core::Tool).invoke([Core::HumanMessage.new("x")] of Core::Message)
      JSON.parse(server.last_body)["tools"]?.should be_nil
      server.close
    end

    it "validates Anthropic tool_choice: no bound tools or unknown forced tool" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start
      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)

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

    it "streams text_delta and input_json_delta, and merges tool_calls" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << anthropic_sse_event({"type" => "message_start"})
        context.response << anthropic_sse_event({"type" => "content_block_start", "index" => 0,
                                                 "content_block" => {"type" => "text", "text" => ""}})
        context.response << anthropic_sse_event({"type" => "content_block_delta", "index" => 0,
                                                 "delta" => {"type" => "text_delta", "text" => "It is "}})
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
                                                 "delta" => {"type" => "text_delta", "text" => "nice"}})
        context.response << anthropic_sse_event({"type" => "message_stop"})
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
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
      final.content.should eq("It is nice")
      final.has_tool_calls?.should be_true
      tc = final.tool_calls.not_nil!.first
      tc.id.should eq("toolu_1")
      tc.name.should eq("weather")
      tc.arguments.should eq(%q({"city": "Paris"}))
      # the initial fragment carries id + name (useful to consumers)
      first_tool_chunk = tool_chunks.first
      first_tool_chunk.id.should eq("toolu_1")
      first_tool_chunk.name.should eq("weather")
      server.close
    end

    it "stream: raises the error event mid-stream (overloaded_error → 529)" do
      server = StubLLMServer.new do |context|
        context.response.headers["Content-Type"] = "text/event-stream"
        context.response << anthropic_sse_event({"type" => "content_block_delta", "index" => 0,
                                                 "delta" => {"type" => "text_delta", "text" => "It is "}})
        context.response << anthropic_sse_event({"type"  => "error",
                                                 "error" => {"type" => "overloaded_error", "message" => "Overloaded"}})
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      received = [] of String
      error = expect_raises(Errors::APIError, /overloaded_error.*Overloaded/) do
        model.stream([Core::HumanMessage.new("x")] of Core::Message) { |c| received << c.content }
      end
      error.status_code.should eq(529)
      received.should eq(["It is "]) # deltas delivered before the error
      server.close
    end

    it "stream: returns usage (message_start + message_delta)" do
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

    it "raises AuthenticationError on 401" do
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

    it "groups consecutive tool_results into a SINGLE user message (parallel calls)" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      tc1 = Core::ToolCall.new("toolu_1", "weather", %q({"city": "Paris"}))
      tc2 = Core::ToolCall.new("toolu_2", "time", "{}")
      msgs = [] of Core::Message
      msgs << Core::HumanMessage.new("weather and time?")
      msgs << Core::AIMessage.new("", tool_calls: [tc1, tc2])
      msgs << Core::ToolMessage.new("20°C", tool_call_id: "toolu_1", name: "weather")
      msgs << Core::ToolMessage.new("2pm", tool_call_id: "toolu_2", name: "time")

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

    it "serializes response_format to output_config.format (strictified schema)" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion(%({"city": "Paris"}))
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      bound = model.with_response_format(Core::ResponseFormat.for(ForecastArgs))
      bound.invoke([Core::HumanMessage.new("Weather in Paris")] of Core::Message)

      output = JSON.parse(server.last_body)["output_config"]["format"]
      output["type"].as_s.should eq("json_schema")
      schema = output["schema"]
      schema["additionalProperties"].as_bool.should be_false
      schema["required"].as_a.map(&.as_s).should contain("temp")
      # the original model is not mutated
      model.response_format.should be_nil
      server.close
    end

    it "rejects ResponseFormat.json_object (no Anthropic equivalent)" do
      server = StubLLMServer.new { |context| }.start
      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)

      expect_raises(ArgumentError, /no generic JSON mode/) do
        model.with_response_format(Core::ResponseFormat.json_object)
      end
      expect_raises(ArgumentError, /no generic JSON mode/) do
        model.response_format = Core::ResponseFormat.json_object
      end
      server.close
    end

    it "raises MalformedResponseError on a 200 with an unexpected body" do
      server = StubLLMServer.new do |context|
        context.response.print %({"status": "ok"})
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url)
      expect_raises(Errors::MalformedResponseError, /without a content array/) do
        model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      end
      server.close
    end
  end

  describe "in-depth review" do
    it "prefixes /v1/messages with the base_url path (proxy)" do
      server = StubLLMServer.new do |context|
        context.response.print anthropic_completion
      end.start

      model = AnthropicChatModel.new("claude-sonnet-4-5", api_key: "t", base_url: server.base_url("/proxy/anthropic"))
      model.invoke([Core::HumanMessage.new("x")] of Core::Message)
      server.last_path.should eq("/proxy/anthropic/v1/messages")
      server.close
    end

    it "omits an empty AIMessage (empty text block rejected by the API)" do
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
