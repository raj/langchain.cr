require "../src/langchain"

# Exemple 5 : Agent autonome ReAct avec Tool Calling et mémoire de conversation.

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
    "Convertit un montant entre deux devises (EUR, USD, JPY, GBP)."
  end

  def execute(args : ConversionArgs) : String
    # Taux simulés
    rate = case {args.from.upcase, args.to.upcase}
           when {"EUR", "USD"} then 1.08
           when {"USD", "EUR"} then 0.92
           else                     1.0
           end
    converted = (args.amount * rate).round(2)
    "#{args.amount} #{args.from} équivaut à #{converted} #{args.to}"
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

puts "== Agent ReAct configuré =="
puts "Outils disponibles : #{tools.tools.keys.join(", ")}"
puts "Mémoire            : #{memory.class} (k=#{memory.k})"

if ENV["OPENAI_API_KEY"]?
  reponse = agent.run("Combien font 150 EUR en USD ?")
  puts "\nRéponse de l'agent :"
  puts reponse.content
else
  puts "\n[Mode démo sans clé API] L'agent autonome est prêt à exécuter la boucle ReAct."
end
