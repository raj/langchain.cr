module LangChain::Core
  # Extraction of strongly typed business objects from a model response,
  # composable at the end of an LCEL chain:
  #
  # ```
  # structured = StructuredOutputRunnable(WeatherReport).new(model)
  # chain = prompt | structured
  # report = chain.invoke({"city" => "Paris"})
  # ```
  #
  # ## Two modes
  #
  # - **prompt** (default, `native: false`): injection of a system instruction
  #   "reply STRICTLY in JSON" then sanitization via
  #   `JsonSanitizer` — works with ALL models (including without
  #   API support for structured outputs).
  # - **native** (`native: true`): constraint delegated to the API via
  #   `with_response_format(ResponseFormat.for(T))` (constrained decoding:
  #   JSON guaranteed to conform to the schema). The `T` type must include
  #   `WithJsonSchema` (verified at compile time) and the model must
  #   implement `with_response_format` (OpenAI-compatible, Anthropic).
  #   `JsonSanitizer` remains applied as a safety belt.
  #
  # ## Automatic repair
  #
  # When parsing the response fails, the failure is not raised
  # immediately: the faulty response and the parsing error are
  # reinjected into the model for another attempt ("OutputFixingParser" pattern
  # from LangChain.py). The `repair_attempts` parameter bounds
  # the number of reinjections; `0` disables repair (failure
  # on the first invalid response). When the budget is exhausted, an `Errors::OutputParserError` is raised,
  # carrying the cause of the last failure.
  class StructuredOutputRunnable(T)
    include Runnable(PromptValue, T)

    def initialize(@model : BaseChatModel, @native : Bool = false, @repair_attempts : Int32 = 2)
      if @repair_attempts < 0
        raise ArgumentError.new("repair_attempts must be positive or zero (got: #{@repair_attempts})")
      end
    end

    def invoke(input : PromptValue, config : RunnableConfig? = nil) : T
      messages = initial_messages(input)
      model = @native ? model_for_native : @model
      attempt = 0
      loop do
        response = model.invoke(ChatPromptValue.new(messages).as(PromptValue), config)
        begin
          return T.from_json(JsonSanitizer.extract(response.content))
        rescue ex : JSON::ParseException
          # Budget exhausted: raise carrying the cause of the last failure.
          if attempt >= @repair_attempts
            raise Errors::OutputParserError.new(
              "The model response is not a valid #{T} after #{attempt + 1} attempt(s): #{ex.message}")
          end
          # Reinjection: the faulty response, then the parsing feedback.
          messages << AIMessage.new(response.content).as(Message)
          messages << HumanMessage.new(repair_message(ex)).as(Message)
          attempt += 1
        end
      end
    end

    # Initial messages: system instruction in prompt mode, input
    # as-is in native mode (JSON is guaranteed by the API). Always
    # a COPY: the repair loop adds messages to it, which must not
    # leak into the caller's prompt.
    private def initial_messages(input : PromptValue) : Array(Message)
      return input.to_messages.dup if @native
      prompt_system = SystemMessage.new(
        "You must reply STRICTLY with a compliant JSON object without any Markdown formatting."
      )
      ([prompt_system.as(Message)] + input.to_messages)
    end

    # Repair feedback: the exact cause of the failure, completed with
    # the expected schema when `T` exposes it.
    private def repair_message(ex : JSON::ParseException) : String
      text = "Your response is not a valid #{T}: #{ex.message}. " \
             "Please reply again STRICTLY with a compliant JSON object, without any Markdown formatting."
      {% if T < ::LangChain::Core::WithJsonSchema %}
        text += " Expected schema: #{T.json_schema.to_json}"
      {% end %}
      text
    end

    # Native mode: API constraint on a copy of the model. The macro guard
    # ensures that prompt mode remains compilable for a `T` without
    # `WithJsonSchema` (the error only appears if `native: true` is used).
    private def model_for_native : BaseChatModel
      {% if T < ::LangChain::Core::WithJsonSchema %}
        @model.with_response_format(ResponseFormat.for(T))
      {% else %}
        raise ArgumentError.new(
          "#{T} must include LangChain::Core::WithJsonSchema for StructuredOutputRunnable(#{T}, native: true)")
      {% end %}
    end
  end
end
