module LangChain::Agents
  # Autonomous agent based on the ReAct paradigm and "Tool Calling".
  # Solves complex tasks by alternating reasoning and tool execution
  # until a final response is obtained.
  class ToolCallingAgent
    getter model : Core::BaseChatModel
    getter tools : Core::ToolRegistry
    getter middlewares : Array(AgentMiddleware)
    getter history : Memory::BaseChatHistory?
    getter max_iterations : Int32
    getter tool_choice : Core::ToolChoice?
    getter? handle_tool_errors : Bool

    # `handle_tool_errors` (default `true`, like LangChain.py's `ToolNode`):
    # a tool error CORRECTABLE BY THE MODEL — `ToolExecutionError`
    # (invalid arguments, tool failure, MCP `isError` result) or
    # `ToolNotFoundError` (hallucinated tool) — is returned to the model as a
    # `ToolMessage` instead of interrupting execution: it can
    # reformulate its call on the next turn. Infrastructure failures
    # (`MCPError` transport, timeouts, API errors) always propagate.
    # `false` restores propagation of all errors.
    def initialize(
      @model : Core::BaseChatModel,
      @tools : Core::ToolRegistry,
      @middlewares = [] of AgentMiddleware,
      @history : Memory::BaseChatHistory? = nil,
      @max_iterations : Int32 = 15,
      @tool_choice : Core::ToolChoice? = nil,
      @handle_tool_errors : Bool = true,
    )
    end

    # Runs the ReAct loop for a given instruction.
    #
    # Tools are (re)bound to the model on EVERY run: a tool
    # registered in the registry after the agent is created is indeed
    # exposed to the model (otherwise it would be executable but invisible to it,
    # a source of `ToolNotFoundError` on a hallucinated call).
    #
    # `tool_choice` (configured on the constructor) controls the calling
    # policy. A BINDING choice — `ToolChoice.required` (the model must
    # act) or `ToolChoice.tool(n)` (specific tool forced) — applies only
    # to the FIRST turn: kept afterwards, it would forbid any final
    # response and the loop would always end in `AgentMaxIterationsError`.
    # Subsequent turns switch back to `auto` (the model decides), while
    # keeping `disable_parallel_tool_use`. `auto` and `none` apply
    # to all turns. NB: `ToolChoice.none` is inconsistent with an agent
    # (ReAct loop without tools) — not forbidden, but pointless.
    #
    # `config` is passed to every model call (`timeout`, callbacks)
    # and exposed to middlewares via `AgentState#config`.
    def run(user_prompt : String, system_prompt : String? = nil,
            config : Core::RunnableConfig? = nil) : Core::AIMessage
      execute(user_prompt, system_prompt, config, streaming: false) { |_| }
    end

    # Streaming of the ReAct loop: incremental events (cf. `AgentStreamEvent`).
    #
    # Emits the model's text deltas, requested tool calls, executed
    # tool results, then the final `AIMessage` (`Final`). A tool error
    # returned to the model (`handle_tool_errors`) is emitted
    # as a `ToolResult` with `tool_error? == true`. Propagated errors
    # (`AgentMaxIterationsError`, API errors, ...) propagate as with
    # `run` — events already emitted remain valid.
    def run_stream(user_prompt : String, system_prompt : String? = nil,
                   config : Core::RunnableConfig? = nil,
                   &on_event : AgentStreamEvent ->) : Core::AIMessage
      execute(user_prompt, system_prompt, config, streaming: true) { |event| on_event.call(event) }
    end

    # Shared implementation of `run` / `run_stream`: same semantics,
    # only the way of calling the model differs (`invoke` vs `stream` +
    # event emission via `on_event`).
    private def execute(user_prompt : String, system_prompt : String?,
                        config : Core::RunnableConfig?, streaming : Bool,
                        &on_event : AgentStreamEvent ->) : Core::AIMessage
      state = AgentState.new(max_iterations: @max_iterations, config: config)
      if sys = system_prompt
        state.messages << Core::SystemMessage.new(sys)
      end

      tool_list = @tools.values
      # First turn: configured choice. Subsequent turns: relaxed choice
      # (lazily bound, only if the loop continues).
      model_with_tools = @model.bind_tools(tool_list, @tool_choice)
      relaxed_choice = follow_up_tool_choice(@tool_choice)
      rebind_after_first_turn = relaxed_choice != @tool_choice
      human = Core::HumanMessage.new(user_prompt)

      # Memory: context from previous turns. The current turn is
      # recorded only on SUCCESS — on failure (iterations
      # exhausted, tool error), the history does not keep an unanswered
      # orphaned question.
      if history = @history
        history.messages.each { |m| state.messages << m }
      end
      state.messages << human

      loop do
        state.iteration += 1
        if state.iteration > state.max_iterations
          raise Errors::AgentMaxIterationsError.new(
            "Maximum number of iterations reached (#{state.max_iterations})"
          )
        end

        if state.iteration == 2 && rebind_after_first_turn
          model_with_tools = @model.bind_tools(tool_list, relaxed_choice)
        end

        @middlewares.each(&.before_step(state))

        # LLM call with the full history passed through. In streaming mode,
        # `stream` yields the deltas then returns the aggregated AIMessage.
        ai_message = if streaming
                       model_with_tools.stream(state.messages, config) do |chunk|
                         unless chunk.content.empty?
                           on_event.call(AgentStreamEvent.text_delta(chunk.content))
                         end
                       end
                     else
                       model_with_tools.invoke(state.messages, config)
                     end
        state.messages << ai_message

        @middlewares.each(&.after_step(state, ai_message))

        # If the AI calls no tools, the final response is ready
        unless ai_message.has_tool_calls?
          if history = @history
            # ONE call: `FileChatHistory` writes the pair in a single atomic
            # rewrite — never a question persisted without its response.
            history.add_messages([human, ai_message] of Core::Message)
          end
          on_event.call(AgentStreamEvent.final(ai_message))
          return ai_message
        end

        # Execution of each tool requested by the model
        ai_message.tool_calls.not_nil!.each do |tc|
          on_event.call(AgentStreamEvent.tool_call_requested(tc))
          tool_result, failed = run_tool(tc)
          on_event.call(AgentStreamEvent.tool_result(tc, tool_result, error: failed))
          tool_msg = Core::ToolMessage.new(
            tool_result,
            tool_call_id: tc.id,
            name: tc.function.name,
            status: failed ? Core::ToolMessage::Status::Error : Core::ToolMessage::Status::Success
          )
          state.messages << tool_msg
        end
      end
    end

    # Executes a tool call. Returns `{result, failed?}`: in
    # `handle_tool_errors` mode, a correctable error becomes a text
    # result returned to the model (cf. `initialize`).
    private def run_tool(tool_call : Core::ToolCall) : Tuple(String, Bool)
      {@tools.execute(tool_call.function.name, tool_call.function.arguments), false}
    rescue ex : Errors::ToolExecutionError | Errors::ToolNotFoundError
      raise ex unless @handle_tool_errors
      {tool_error_message(tool_call, ex), true}
    end

    # Error feedback intended for the model: exact cause + available
    # tools if the requested tool does not exist.
    private def tool_error_message(tool_call : Core::ToolCall, ex : Exception) : String
      message = "Error calling tool '#{tool_call.function.name}': #{ex.message}"
      if ex.is_a?(Errors::ToolNotFoundError)
        message += ". Available tools: #{@tools.tools.keys.join(", ")}"
      end
      message + ". Fix the call and try again, or respond without this tool."
    end

    # Calling policy for turns after the first: a binding choice
    # (`required`, forced tool) is relaxed to `auto`
    # (keeping `disable_parallel_tool_use`); others are kept.
    private def follow_up_tool_choice(choice : Core::ToolChoice?) : Core::ToolChoice?
      return choice unless choice && (choice.required? || choice.tool?)
      choice.disable_parallel_tool_use ? Core::ToolChoice.auto(disable_parallel_tool_use: true) : nil
    end
  end
end
