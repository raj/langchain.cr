require "../spec_helper"
require "../support/scripted_chat_model"

# Spy middleware to validate interception of each turn
class SpyMiddleware < LangChain::Agents::AgentMiddleware
  getter before_count = 0
  getter after_count = 0
  getter seen_tags = [] of Array(String)

  def before_step(state : LangChain::Agents::AgentState) : Nil
    @before_count += 1
    state.config.try { |c| @seen_tags << c.tags }
  end

  def after_step(state : LangChain::Agents::AgentState, step_message : LangChain::Core::Message) : Nil
    @after_count += 1
  end
end

struct LocationArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema
  getter user : String
end

struct WeatherArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema
  getter city : String
end

# Streaming scripted model: each turn = text deltas + (tool_calls OR final answer).
# `invoke` and `stream` consume the same sequence of steps; `stream` yields the deltas.
class ScriptedStreamAgentModel < LangChain::Core::BaseChatModel
  property steps = [] of Tuple(Array(String), Array(LangChain::Core::ToolCall)?)
  property calls = [] of Array(LangChain::Core::Message)
  @step = 0

  def invoke(input : LangChain::Core::PromptValue, config = nil) : LangChain::Core::AIMessage
    @calls << input.to_messages
    build_message
  end

  def stream(messages : Array(LangChain::Core::Message), config : LangChain::Core::RunnableConfig? = nil,
             &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    deltas, tool_calls = @steps[@step]
    deltas.each { |d| yield LangChain::Core::AIMessageChunk.new(d) unless d.empty? }
    @step += 1
    LangChain::Core::AIMessage.new(deltas.join, tool_calls: tool_calls)
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    self
  end

  private def build_message
    deltas, tool_calls = @steps[@step]
    @step += 1
    LangChain::Core::AIMessage.new(deltas.join, tool_calls: tool_calls)
  end
end

# ToolMessages from the conversation passed to the model (NB: `calls` references
# the agent's state array — we read the final conversation).
def tool_messages(model : ScriptedChatModel) : Array(LangChain::Core::ToolMessage)
  model.calls.last.compact_map(&.as?(LangChain::Core::ToolMessage))
end

# Streaming model that records the config received by `stream`.
class RecordingStreamModel < LangChain::Core::BaseChatModel
  property received_config : LangChain::Core::RunnableConfig? = nil

  def invoke(input : LangChain::Core::PromptValue, config : LangChain::Core::RunnableConfig? = nil) : LangChain::Core::AIMessage
    LangChain::Core::AIMessage.new("ok")
  end

  def stream(messages : Array(LangChain::Core::Message), config : LangChain::Core::RunnableConfig? = nil,
             &block : LangChain::Core::AIMessageChunk ->) : LangChain::Core::AIMessage
    @received_config = config
    LangChain::Core::AIMessage.new("ok")
  end

  def bind_tools(tools : Array(LangChain::Core::Tool),
                 tool_choice : LangChain::Core::ToolChoice? = nil) : LangChain::Core::BaseChatModel
    self
  end
end

# History that records batched additions (an array of contents per call).
class BatchRecordingHistory < LangChain::Memory::InMemoryChatHistory
  getter batches = [] of Array(String)

  def add_messages(msgs : Array(LangChain::Core::Message)) : Nil
    @batches << msgs.map(&.content)
    super
  end
end

module LangChain::Agents
  describe ToolCallingAgent do
    it "solves a multi-step problem involving 2 successive tools without human intervention" do
      # Tool definitions
      registry = Core::ToolRegistry.new
      registry.register(Core::TypedLambdaTool(LocationArgs).new("get_user_location", "Locates the user") do |args|
        args.user == "alice" ? "Paris" : "Unknown"
      end)
      registry.register(Core::TypedLambdaTool(WeatherArgs).new("get_weather", "Weather for a city") do |args|
        "18°C and sunny in #{args.city}"
      end)

      # Scripted model setup:
      # Turn 1: Call to get_user_location
      # Turn 2: Call to get_weather with the city obtained
      # Turn 3: Final answer
      step1 = Core::AIMessage.new(
        "",
        tool_calls: [Core::ToolCall.new(
          id: "call_loc_1",
          name: "get_user_location",
          arguments: %({"user": "alice"})
        )]
      )

      step2 = Core::AIMessage.new(
        "",
        tool_calls: [Core::ToolCall.new(
          id: "call_weather_1",
          name: "get_weather",
          arguments: %({"city": "Paris"})
        )]
      )

      step3 = Core::AIMessage.new("It is 18°C and sunny in Paris at Alice's.")

      model = ScriptedChatModel.new([step1, step2, step3])
      middleware = SpyMiddleware.new

      agent = ToolCallingAgent.new(
        model: model,
        tools: registry,
        middlewares: [middleware.as(AgentMiddleware)],
        max_iterations: 5
      )

      final_answer = agent.run("What is the weather like at Alice's?", system_prompt: "You are helpful.")

      final_answer.content.should eq("It is 18°C and sunny in Paris at Alice's.")
      middleware.before_count.should eq(3)
      middleware.after_count.should eq(3)
    end

    it "stops execution and raises AgentMaxIterationsError if max_iterations is exceeded" do
      registry = Core::ToolRegistry.new
      registry.register(Core::LambdaTool.new("loop_tool", "Looping tool") { "ok" })

      # Model that indefinitely generates a tool call
      infinite_tool_call = -> {
        Core::AIMessage.new(
          "",
          tool_calls: [Core::ToolCall.new(
            id: "call_inf",
            name: "loop_tool",
            arguments: "{}"
          )]
        )
      }

      responses = (1..10).map { infinite_tool_call.call }
      model = ScriptedChatModel.new(responses)

      agent = ToolCallingAgent.new(
        model: model,
        tools: registry,
        max_iterations: 3
      )

      expect_raises(Errors::AgentMaxIterationsError, /Maximum number of iterations reached \(3\)/) do
        agent.run("Infinite loop")
      end
    end

    it "persists the question/answer pair in ONE call (never an orphan question)" do
      # Review: two add_message calls = two FileChatHistory rewrites — a
      # failure in between left the question without its answer.
      history = BatchRecordingHistory.new
      model = ScriptedChatModel.new([Core::AIMessage.new("Hello!")])
      ToolCallingAgent.new(model: model, tools: Core::ToolRegistry.new, history: history).run("Hi")

      history.batches.should eq([["Hi", "Hello!"]])
      history.messages.map(&.content).should eq(["Hi", "Hello!"])
    end

    it "restores the context of a previous turn when memory is configured" do
      registry = Core::ToolRegistry.new
      history = Memory::InMemoryChatHistory.new

      # Turn 1
      model1 = ScriptedChatModel.new([Core::AIMessage.new("Nice to meet you, Bob!")])
      agent1 = ToolCallingAgent.new(model: model1, tools: registry, history: history)
      agent1.run("My name is Bob")

      history.messages.size.should eq(2)
      history.messages[0].content.should eq("My name is Bob")
      history.messages[1].content.should eq("Nice to meet you, Bob!")

      # Turn 2
      model2 = ScriptedChatModel.new([Core::AIMessage.new("Your name is Bob.")])
      agent2 = ToolCallingAgent.new(model: model2, tools: registry, history: history)
      agent2.run("What is my first name?")

      # Verify that turn 2's prompt included turn 1's messages
      last_call_messages = model2.calls.first
      last_call_messages.map(&.content).should contain("My name is Bob")
      last_call_messages.map(&.content).should contain("Nice to meet you, Bob!")
      last_call_messages.map(&.content).should contain("What is my first name?")
    end

    it "exposes to the model a tool registered AFTER the agent was created" do
      registry = Core::ToolRegistry.new
      model = ScriptedChatModel.new([Core::AIMessage.new("ok")])

      agent = ToolCallingAgent.new(model: model, tools: registry)
      # Late registration: re-binding on run must expose it to the model.
      registry.register(Core::LambdaTool.new("late_tool", "Registered late") { "ok" })

      agent.run("question")
      model.bound_tools_list.map(&.name).should contain("late_tool")
    end

    it "passes its tool_choice to the bound model (forcing a specific tool)" do
      registry = Core::ToolRegistry.new
      registry.register(Core::LambdaTool.new("tool_a", "Tool A") { "a" })
      registry.register(Core::LambdaTool.new("tool_b", "Tool B") { "b" })

      model = ScriptedChatModel.new([Core::AIMessage.new("ok")])
      agent = ToolCallingAgent.new(
        model: model,
        tools: registry,
        tool_choice: Core::ToolChoice.tool("tool_b")
      )

      agent.run("question")
      model.bound_tool_choice.should eq(Core::ToolChoice.tool("tool_b"))
    end

    it "does not record the turn in memory if the agent fails" do
      registry = Core::ToolRegistry.new
      registry.register(Core::LambdaTool.new("loop_tool", "Looping tool") { "ok" })
      history = Memory::InMemoryChatHistory.new

      infinite_tool_call = -> {
        Core::AIMessage.new(
          "",
          tool_calls: [Core::ToolCall.new(
            id: "call_inf",
            name: "loop_tool",
            arguments: "{}"
          )]
        )
      }
      model = ScriptedChatModel.new((1..10).map { infinite_tool_call.call })

      agent = ToolCallingAgent.new(
        model: model,
        tools: registry,
        history: history,
        max_iterations: 3
      )

      expect_raises(Errors::AgentMaxIterationsError) do
        agent.run("Infinite loop")
      end

      # No orphan question without an answer in the history.
      history.messages.should be_empty
    end

    describe "#run_stream" do
      it "streams the complete loop: deltas, tool call, result, final" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("search", "Search") { "42, the answer" })

        # Turn 1: partial reasoning + tool call; turn 2: final answer.
        model = ScriptedStreamAgentModel.new
        model.steps << {["I'm looking", "..."], [Core::ToolCall.new(id: "call_1", name: "search", arguments: "{}")]}
        model.steps << {["Here it is", "!"], nil}

        agent = ToolCallingAgent.new(model: model, tools: registry)
        events = [] of AgentStreamEvent
        returned = agent.run_stream("q") { |event| events << event }

        events.map(&.kind).should eq([
          AgentStreamEvent::Kind::TextDelta,
          AgentStreamEvent::Kind::TextDelta,
          AgentStreamEvent::Kind::ToolCallRequested,
          AgentStreamEvent::Kind::ToolResult,
          AgentStreamEvent::Kind::TextDelta,
          AgentStreamEvent::Kind::TextDelta,
          AgentStreamEvent::Kind::Final,
        ])

        # Text deltas in order
        events[0].delta.should eq("I'm looking")
        events[1].delta.should eq("...")
        events[4].delta.should eq("Here it is")
        events[5].delta.should eq("!")

        # Tool call requested (before execution)
        requested = events[2].tool_call.not_nil!
        requested.name.should eq("search")
        requested.id.should eq("call_1")
        events[2].tool_call_requested?.should be_true

        # Tool result
        events[3].tool_result?.should be_true
        events[3].tool_call.not_nil!.id.should eq("call_1")
        events[3].tool_result.should eq("42, the answer")

        # Final: complete AIMessage
        final_event = events.last
        final_event.final?.should be_true
        final_event.final_message.not_nil!.content.should eq("Here it is!")

        # The return value of run_stream is the final AIMessage emitted
        returned.content.should eq(final_event.final_message.not_nil!.content)
        returned.has_tool_calls?.should be_false
      end

      it "records memory only on success (human + final ai)" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("search", "Search") { "ok" })
        history = Memory::InMemoryChatHistory.new

        model = ScriptedStreamAgentModel.new
        model.steps << {["I'm looking"], [Core::ToolCall.new(id: "call_1", name: "search", arguments: "{}")]}
        model.steps << {["Here it is!"], nil}

        agent = ToolCallingAgent.new(model: model, tools: registry, history: history)
        agent.run_stream("q") { |_| }

        history.messages.size.should eq(2)
        history.messages[0].content.should eq("q")
        history.messages[1].content.should eq("Here it is!")
      end

      it "runs the middlewares at each turn as run does" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("search", "Search") { "ok" })

        model = ScriptedStreamAgentModel.new
        model.steps << {["I'm looking"], [Core::ToolCall.new(id: "call_1", name: "search", arguments: "{}")]}
        model.steps << {["Here it is!"], nil}

        middleware = SpyMiddleware.new
        agent = ToolCallingAgent.new(
          model: model,
          tools: registry,
          middlewares: [middleware.as(AgentMiddleware)]
        )
        agent.run_stream("q") { |_| }

        middleware.before_count.should eq(2)
        middleware.after_count.should eq(2)
      end

      it "propagates AgentMaxIterationsError without emitting a Final event" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("loop_tool", "Looping tool") { "ok" })

        infinite = {[""], [Core::ToolCall.new(id: "call_inf", name: "loop_tool", arguments: "{}")]}
        model = ScriptedStreamAgentModel.new
        10.times { model.steps << infinite }

        agent = ToolCallingAgent.new(model: model, tools: registry, max_iterations: 2)

        events = [] of AgentStreamEvent
        expect_raises(Errors::AgentMaxIterationsError) do
          agent.run_stream("Infinite loop") { |event| events << event }
        end

        events.any?(&.final?).should be_false
        # Events already emitted remain valid (tool calls + results)
        events.map(&.kind).should eq([
          AgentStreamEvent::Kind::ToolCallRequested,
          AgentStreamEvent::Kind::ToolResult,
          AgentStreamEvent::Kind::ToolCallRequested,
          AgentStreamEvent::Kind::ToolResult,
        ])
      end

      it "run (non-stream) remains unchanged and emits nothing" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("search", "Search") { "42, the answer" })

        model = ScriptedStreamAgentModel.new
        model.steps << {["I'm looking", "..."], [Core::ToolCall.new(id: "call_1", name: "search", arguments: "{}")]}
        model.steps << {["Here it is", "!"], nil}

        agent = ToolCallingAgent.new(model: model, tools: registry)
        answer = agent.run("q")

        answer.content.should eq("Here it is!")
        answer.has_tool_calls?.should be_false
        # invoke and stream consume the same sequence: 2 turns in total
        model.calls.size.should eq(2)
      end
    end

    describe "tool errors (handle_tool_errors)" do
      # Review: a ToolExecutionError interrupted the whole run — the
      # model could never correct an invalid call.

      it "returns an arguments error to the model, which corrects it on the next turn" do
        registry = Core::ToolRegistry.new
        registry.register(Core::TypedLambdaTool(WeatherArgs).new("get_weather", "Weather") do |args|
          "18°C in #{args.city}"
        end)

        bad_call = Core::AIMessage.new("", tool_calls: [
          Core::ToolCall.new(id: "c1", name: "get_weather", arguments: %({"town": "Paris"})),
        ])
        good_call = Core::AIMessage.new("", tool_calls: [
          Core::ToolCall.new(id: "c2", name: "get_weather", arguments: %({"city": "Paris"})),
        ])
        model = ScriptedChatModel.new([bad_call, good_call, Core::AIMessage.new("18°C in Paris.")])

        result = ToolCallingAgent.new(model: model, tools: registry).run("Weather?")

        result.content.should eq("18°C in Paris.")
        model.calls.size.should eq(3)
        error_msg, ok_msg = tool_messages(model)
        error_msg.tool_call_id.should eq("c1")
        error_msg.error?.should be_true
        ok_msg.error?.should be_false
        error_msg.content.should contain("Invalid arguments for tool 'get_weather'")
        error_msg.content.should contain("Fix the call")
        ok_msg.tool_call_id.should eq("c2")
        ok_msg.content.should eq("18°C in Paris")
      end

      it "returns a hallucinated tool to the model with the list of available tools" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("tool_a", "Tool A") { "a" })

        hallucinated = Core::AIMessage.new("", tool_calls: [
          Core::ToolCall.new(id: "c1", name: "nonexistent", arguments: "{}"),
        ])
        model = ScriptedChatModel.new([hallucinated, Core::AIMessage.new("done")])

        ToolCallingAgent.new(model: model, tools: registry).run("q").content.should eq("done")
        feedback = tool_messages(model).first.content
        feedback.should contain("Tool not found: nonexistent")
        feedback.should contain("Available tools: tool_a")
      end

      it "normalizes and returns any exception raised by the tool" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("boom", "Fails") { |_| raise "division by zero" })

        call = Core::AIMessage.new("", tool_calls: [Core::ToolCall.new(id: "c1", name: "boom", arguments: "{}")])
        model = ScriptedChatModel.new([call, Core::AIMessage.new("sorry")])

        ToolCallingAgent.new(model: model, tools: registry).run("q").content.should eq("sorry")
        tool_messages(model).first.content.should contain("division by zero")
      end

      it "propagates the error if handle_tool_errors: false (historical behavior)" do
        registry = Core::ToolRegistry.new
        registry.register(Core::TypedLambdaTool(WeatherArgs).new("get_weather", "Weather") { |args| args.city })
        call = Core::AIMessage.new("", tool_calls: [
          Core::ToolCall.new(id: "c1", name: "get_weather", arguments: %({})),
        ])
        model = ScriptedChatModel.new([call, Core::AIMessage.new("never reached")])
        agent = ToolCallingAgent.new(model: model, tools: registry, handle_tool_errors: false)

        expect_raises(Errors::ToolExecutionError, /Invalid arguments/) { agent.run("q") }
        model.calls.size.should eq(1)
      end

      it "always propagates infrastructure failures (transport MCPError)" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("remote", "MCP tool") do |_|
          raise Errors::MCPError.new("MCP connection closed unexpectedly")
        end)
        call = Core::AIMessage.new("", tool_calls: [Core::ToolCall.new(id: "c1", name: "remote", arguments: "{}")])
        model = ScriptedChatModel.new([call, Core::AIMessage.new("never reached")])

        expect_raises(Errors::MCPError, /MCP connection closed/) do
          ToolCallingAgent.new(model: model, tools: registry).run("q")
        end
      end

      it "run_stream signals failure via ToolResult#tool_error?" do
        registry = Core::ToolRegistry.new
        registry.register(Core::TypedLambdaTool(WeatherArgs).new("get_weather", "Weather") { |args| args.city })

        model = ScriptedStreamAgentModel.new
        model.steps << {[""], [Core::ToolCall.new(id: "c1", name: "get_weather", arguments: %({}))]}
        model.steps << {["ok"], nil}

        events = [] of AgentStreamEvent
        ToolCallingAgent.new(model: model, tools: registry).run_stream("q") { |e| events << e }

        result_event = events.find!(&.tool_result?)
        result_event.tool_error?.should be_true
        result_event.tool_result.not_nil!.should contain("Invalid arguments")
        events.last.final?.should be_true
      end
    end

    describe "binding tool_choice limited to the first turn" do
      # Review: a `required` choice / forced tool maintained at every turn
      # prevented any final answer → guaranteed AgentMaxIterationsError.

      it "ToolChoice.required: forced on turn 1, released afterwards — the agent concludes" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("tool_a", "Tool A") { "a" })
        call = Core::AIMessage.new("", tool_calls: [Core::ToolCall.new(id: "c1", name: "tool_a", arguments: "{}")])
        model = ScriptedChatModel.new([call, Core::AIMessage.new("final answer")])

        agent = ToolCallingAgent.new(model: model, tools: registry,
          tool_choice: Core::ToolChoice.required, max_iterations: 3)

        agent.run("q").content.should eq("final answer")
        model.call_tool_choices.should eq([Core::ToolChoice.required, nil])
      end

      it "ToolChoice.tool(n) with disable_parallel_tool_use: released to auto while keeping the flag" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("tool_a", "Tool A") { "a" })
        call = Core::AIMessage.new("", tool_calls: [Core::ToolCall.new(id: "c1", name: "tool_a", arguments: "{}")])
        model = ScriptedChatModel.new([call, call, Core::AIMessage.new("done")])

        forced = Core::ToolChoice.tool("tool_a", disable_parallel_tool_use: true)
        ToolCallingAgent.new(model: model, tools: registry, tool_choice: forced).run("q")

        relaxed = Core::ToolChoice.auto(disable_parallel_tool_use: true)
        model.call_tool_choices.should eq([forced, relaxed, relaxed])
      end

      it "ToolChoice.auto is kept at every turn" do
        registry = Core::ToolRegistry.new
        registry.register(Core::LambdaTool.new("tool_a", "Tool A") { "a" })
        call = Core::AIMessage.new("", tool_calls: [Core::ToolCall.new(id: "c1", name: "tool_a", arguments: "{}")])
        model = ScriptedChatModel.new([call, Core::AIMessage.new("done")])

        choice = Core::ToolChoice.auto(disable_parallel_tool_use: true)
        ToolCallingAgent.new(model: model, tools: registry, tool_choice: choice).run("q")

        model.call_tool_choices.should eq([choice, choice])
      end
    end
  end

  describe "propagation of RunnableConfig" do
    it "AgentExecutor#invoke passes the config to the model and the middlewares" do
      # Review: the LCEL config (timeout, tags...) was ignored by the executor.
      registry = Core::ToolRegistry.new
      registry.register(Core::LambdaTool.new("tool_a", "Tool A") { "a" })
      call = Core::AIMessage.new("", tool_calls: [Core::ToolCall.new(id: "c1", name: "tool_a", arguments: "{}")])
      model = ScriptedChatModel.new([call, Core::AIMessage.new("done")])
      spy = SpyMiddleware.new
      agent = ToolCallingAgent.new(model: model, tools: registry, middlewares: [spy.as(AgentMiddleware)])

      config = Core::RunnableConfig.new(tags: ["prod"], timeout: 5.seconds)
      AgentExecutor.new(agent).invoke("q", config).content.should eq("done")

      model.call_configs.should eq([config, config])
      spy.seen_tags.should eq([["prod"], ["prod"]])
    end

    it "run_stream passes the config to the model's streaming" do
      model = RecordingStreamModel.new
      config = Core::RunnableConfig.new(timeout: 3.seconds)
      ToolCallingAgent.new(model: model, tools: Core::ToolRegistry.new).run_stream("q", config: config) { |_| }
      model.received_config.should eq(config)
    end
  end

  describe AgentExecutor do
    it "runs as an LCEL Runnable" do
      registry = Core::ToolRegistry.new
      model = ScriptedChatModel.new([Core::AIMessage.new("Final answer from the executor")])
      agent = ToolCallingAgent.new(model: model, tools: registry)
      executor = AgentExecutor.new(agent, system_prompt: "System")

      # Invokable as a Runnable(String, AIMessage)
      result = executor.invoke("Question")
      result.content.should eq("Final answer from the executor")
    end

    it "run_stream delegates to ToolCallingAgent#run_stream" do
      registry = Core::ToolRegistry.new

      model = ScriptedStreamAgentModel.new
      model.steps << {["Final ", "answer"], nil}

      agent = ToolCallingAgent.new(model: model, tools: registry)
      executor = AgentExecutor.new(agent, system_prompt: "System")

      events = [] of AgentStreamEvent
      result = executor.run_stream("Question") { |event| events << event }

      result.content.should eq("Final answer")
      events.map(&.kind).should eq([
        AgentStreamEvent::Kind::TextDelta,
        AgentStreamEvent::Kind::TextDelta,
        AgentStreamEvent::Kind::Final,
      ])
      events.last.final_message.not_nil!.content.should eq("Final answer")
    end
  end
end
