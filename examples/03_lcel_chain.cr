require "../src/langchain"

# Exemple 3 : Composition typée LCEL (LangChain Expression Language).
# Pipeline composable : `PromptTemplate | BaseChatModel | OutputParser`.

prompt = LangChain::Core::PromptTemplate.from_template(
  "Traduis l'expression suivante en espagnol, italien et japonais : {expression}"
)

model = LangChain::Providers::OpenAIChatModel.new(
  "gpt-4o-mini",
  api_key: ENV["OPENAI_API_KEY"]? || "dummy"
)

parser = LangChain::Core::StringOutputParser.new

# Composition via l'opérateur pipe (|)
chain = prompt | model | parser

puts "== Chaîne LCEL assemblée =="
puts "Entrée : Hash(String, String) -> Prompt -> Model -> OutputParser -> String"

if ENV["OPENAI_API_KEY"]?
  result = chain.invoke({"expression" => "Bonjour tout le monde"})
  puts "\nRésultat :"
  puts result
else
  puts "\n[Mode démo sans clé API] Chaîne validée à la compilation."
end
