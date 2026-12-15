require "../src/langchain"

# Example 3: Typed LCEL (LangChain Expression Language) composition.
# Composable pipeline: `PromptTemplate | BaseChatModel | OutputParser`.

prompt = LangChain::Core::PromptTemplate.from_template(
  "Translate the following expression into Spanish, Italian and Japanese: {expression}"
)

model = LangChain::Providers::OpenAIChatModel.new(
  "gpt-4o-mini",
  api_key: ENV["OPENAI_API_KEY"]? || "dummy"
)

parser = LangChain::Core::StringOutputParser.new

# Composition via the pipe operator (|)
chain = prompt | model | parser

puts "== LCEL chain assembled =="
puts "Input: Hash(String, String) -> Prompt -> Model -> OutputParser -> String"

if ENV["OPENAI_API_KEY"]?
  result = chain.invoke({"expression" => "Hello everyone"})
  puts "\nResult:"
  puts result
else
  puts "\n[Demo mode without an API key] Chain validated at compile time."
end
