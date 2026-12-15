require "../src/langchain"

# Example 6: Using a local Ollama server (no API key).
# Make sure Ollama is running: `ollama run llama3.1`.

model = LangChain::Providers::OllamaChatModel.new("llama3.1")
embeddings = LangChain::Providers::OllamaEmbeddings.new("nomic-embed-text")

puts "== Local Ollama configuration =="
puts "Chat model       : #{model.model} (#{model.base_url})"
puts "Embeddings model : #{embeddings.model} (#{embeddings.base_url})"

prompt = LangChain::Core::PromptTemplate.from_template("Give 3 good reasons to learn {subject}:")
chain = prompt | model | LangChain::Core::StringOutputParser.new

puts "\nTo run locally:"
puts %(chain.invoke({"subject" => "the Crystal language"}))
