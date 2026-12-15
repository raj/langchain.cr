require "../src/langchain"

# Example 2: Real-time token streaming via a block (SSE) and CSP channels.
# Requires OPENAI_API_KEY for a real network call.

api_key = ENV["OPENAI_API_KEY"]? || "demo_key"
model = LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini", api_key: api_key)

messages = [
  LangChain::Core::HumanMessage.new("Tell a very short fable about a crab and a pearl."),
] of LangChain::Core::Message

if ENV["OPENAI_API_KEY"]?
  puts "== 1. Streaming via a block (real-time iterator) =="
  full_response = model.stream(messages) do |chunk|
    print chunk.content
    STDOUT.flush
  end
  puts "\n\nFull reassembled response (#{full_response.content.size} bytes)."

  puts "\n== 2. Streaming via a Crystal Channel (CSP producer / consumer) =="
  channel = model.stream_channel(messages)
  while chunk = channel.receive?
    print chunk.content
    STDOUT.flush
  end
  puts "\nChannel closed."
else
  puts "[Demo mode without an API key] Streaming configured for #{model.model}."
  puts "Set OPENAI_API_KEY to see tokens stream live."
end
