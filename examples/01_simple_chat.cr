require "../src/langchain"

# Example 1: Simple conversation with an OpenAI or compatible chat model.
# Requires the OPENAI_API_KEY environment variable for a live network call.

api_key = ENV["OPENAI_API_KEY"]? || "demo_key"
model = LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini", api_key: api_key)

messages = [
  LangChain::Core::SystemMessage.new("You are a concise and accurate assistant."),
  LangChain::Core::HumanMessage.new("Explain the philosophy of the Crystal language in 2 sentences."),
] of LangChain::Core::Message

puts "== Direct calls with #{model.model} =="

if ENV["OPENAI_API_KEY"]?
  response = model.invoke(messages)
  puts "\nModel response:"
  puts response.content

  if usage = response.usage
    puts "\nToken usage:"
    puts "  Prompt     : #{usage.prompt_tokens}"
    puts "  Completion : #{usage.completion_tokens}"
    puts "  Total      : #{usage.total_tokens}"
  end
else
  puts "\n[Demo mode without an API key]"
  puts "The model is configured for #{model.base_url} with the #{model.model} model."
  puts "Export OPENAI_API_KEY=... to trigger the real network call."
end
