require "../src/langchain"

# Exemple 2 : Streaming de tokens en temps réel via bloc (SSE) et canaux CSP.
# Nécessite OPENAI_API_KEY pour l'exécution réseau réelle.

api_key = ENV["OPENAI_API_KEY"]? || "demo_key"
model = LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini", api_key: api_key)

messages = [
  LangChain::Core::HumanMessage.new("Raconte une fable très courte sur un crabe et une perle."),
] of LangChain::Core::Message

if ENV["OPENAI_API_KEY"]?
  puts "== 1. Streaming via bloc (itérateur temps réel) =="
  full_response = model.stream(messages) do |chunk|
    print chunk.content
    STDOUT.flush
  end
  puts "\n\nRéponse complète reconstituée (#{full_response.content.size} octets)."

  puts "\n== 2. Streaming via Channel Crystal (CSP producteur / consommateur) =="
  channel = model.stream_channel(messages)
  while chunk = channel.receive?
    print chunk.content
    STDOUT.flush
  end
  puts "\nCanal clos."
else
  puts "[Mode démo sans clé API] Streaming configuré pour #{model.model}."
  puts "Définissez OPENAI_API_KEY pour voir les tokens s'afficher en direct."
end
