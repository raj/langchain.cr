require "../src/langchain"

# Exemple 1 : Dialogue simple avec un modèle de chat OpenAI ou compatible.
# Nécessite la variable d'environnement OPENAI_API_KEY pour l'exécution réseau.

api_key = ENV["OPENAI_API_KEY"]? || "demo_key"
model = LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini", api_key: api_key)

messages = [
  LangChain::Core::SystemMessage.new("Tu es un assistant concis et précis."),
  LangChain::Core::HumanMessage.new("Explique la philosophie du langage Crystal en 2 phrases."),
] of LangChain::Core::Message

puts "== Invocations directes avec #{model.model} =="

if ENV["OPENAI_API_KEY"]?
  response = model.invoke(messages)
  puts "\nRéponse du modèle :"
  puts response.content

  if usage = response.usage
    puts "\nUsage des tokens :"
    puts "  Prompt     : #{usage.prompt_tokens}"
    puts "  Complétion : #{usage.completion_tokens}"
    puts "  Total      : #{usage.total_tokens}"
  end
else
  puts "\n[Mode démo sans clé API]"
  puts "Le modèle est configuré pour #{model.base_url} avec le modèle #{model.model}."
  puts "Exportez OPENAI_API_KEY=... pour déclencher l'appel réseau réel."
end
