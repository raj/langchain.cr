require "../src/langchain"

# Example 9: OpenRouter with a free model (`:free`).
#
# OpenRouter is an OpenAI-compatible endpoint: no dedicated provider,
# we use `OpenAICompatibleChatModel` with its `base_url`
# (`https://openrouter.ai/api/v1`) and an `sk-or-…` key.
#
# Prerequisite: an OpenRouter key, read from the environment
# (`OPENROUTER_API_KEY`, or `OPENROUTER_KEY`) or from a `.env` file
# at the root of the repository (ignored by Git — see `.env.example`):
#
#     cp .env.example .env   # then fill in your key
#     crystal run examples/09_openrouter_free.cr
#
# The default free model can be overridden via `OPENROUTER_MODEL`
# (`:free` slugs change regularly on OpenRouter).
# Note: `:free` models are rate-limited and their availability
# varies — in case of a 429 error, try again later or change models.

# Crystal does not load `.env` by itself: a small local reader for this
# example (no added dependency). The real environment takes precedence.
def dotenv_value(*names : String) : String?
  names.each do |name|
    value = ENV[name]?
    return value if value && !value.empty?
  end

  candidates = [
    ".env",
    File.join(File.dirname(__FILE__), "..", ".env"),
  ]
  candidates.each do |candidate|
    next unless File.exists?(candidate)

    File.each_line(candidate) do |line|
      line = line.strip
      next if line.empty? || line.starts_with?("#")

      key, _, value = line.partition("=")
      value = value.strip.strip('"').strip('\'')
      return value if !value.empty? && names.includes?(key.strip)
    end
  end
  nil
end

api_key = dotenv_value("OPENROUTER_API_KEY", "OPENROUTER_KEY")
model_id = dotenv_value("OPENROUTER_MODEL") || "meta/muse-ember-1.1:free"

model = LangChain::Providers::OpenAICompatibleChatModel.new(
  model_id,
  api_key: api_key || "demo_key",
  base_url: "https://openrouter.ai/api/v1",
)

messages = [
  LangChain::Core::SystemMessage.new("You are a concise and accurate assistant."),
  LangChain::Core::HumanMessage.new("Explain the philosophy of the Crystal language in 2 sentences."),
] of LangChain::Core::Message

puts "== OpenRouter (free model #{model.model}) =="
puts "Endpoint: #{model.base_url}"

if api_key
  begin
    response = model.invoke(messages)
    puts "\nModel response:"
    puts response.content

    if usage = response.usage
      puts "\nToken usage:"
      puts "  Prompt     : #{usage.prompt_tokens}"
      puts "  Completion : #{usage.completion_tokens}"
      puts "  Total      : #{usage.total_tokens}"
    end
  rescue ex : LangChain::Errors::RateLimitError
    # Common on shared free pools, even after the client's internal
    # retries: display it cleanly rather than as a stack trace.
    puts "\nFree model rate-limited (429) on the OpenRouter side (after retries)."
    puts "Try again later, or choose another free model:"
    puts "  OPENROUTER_MODEL=google/gemma-4-31b-it:free crystal run examples/09_openrouter_free.cr"
  end
else
  puts "\n[Demo mode without an API key]"
  puts "No key found (neither OPENROUTER_API_KEY/OPENROUTER_KEY in"
  puts "the environment, nor a .env file at the root of the repository)."
  puts "Fill in .env (see .env.example) to trigger the real network call."
end
