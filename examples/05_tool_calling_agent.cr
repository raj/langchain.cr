require "../src/langchain"

# Example 5: Autonomous ReAct agent with Tool Calling and conversation memory.

struct ConversionArgs
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter amount : Float64
  getter from : String
  getter to : String
end

class CurrencyConverterTool < LangChain::Core::TypedTool(ConversionArgs)
  def name : String
    "convert_currency"
  end

  def description : String
    "Converts an amount between two currencies (EUR, USD, JPY, GBP)."
  end

  def execute(args : ConversionArgs) : String
    # Simulated rates
    rate = case {args.from.upcase, args.to.upcase}
           when {"EUR", "USD"} then 1.08
           when {"USD", "EUR"} then 0.92
           else                     1.0
           end
    converted = (args.amount * rate).round(2)
    "#{args.amount} #{args.from} is equivalent to #{converted} #{args.to}"
  end
end

tools = LangChain::Core::ToolRegistry.new
tools.register(CurrencyConverterTool.new)

memory = LangChain::Memory::WindowBufferMemory.new(k: 6)
model = LangChain::Providers::OpenAIChatModel.new(
  "gpt-4o-mini",
  api_key: ENV["OPENAI_API_KEY"]? || "dummy"
)

agent = LangChain::Agents::ToolCallingAgent.new(
  model: model,
  tools: tools,
  history: memory
)

puts "== ReAct agent configured =="
puts "Available tools : #{tools.tools.keys.join(", ")}"
puts "Memory          : #{memory.class} (k=#{memory.k})"

if ENV["OPENAI_API_KEY"]?
  response = agent.run("How much is 150 EUR in USD?")
  puts "\nAgent response:"
  puts response.content
else
  puts "\n[Demo mode without an API key] The autonomous agent is ready to run the ReAct loop."
end
