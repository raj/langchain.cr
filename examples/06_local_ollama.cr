require "../src/langchain"

# Exemple 6 : Utilisation d'un serveur local Ollama (sans clé d'API).
# Assurez-vous qu'Ollama est lancé : `ollama run llama3.1`.

model = LangChain::Providers::OllamaChatModel.new("llama3.1")
embeddings = LangChain::Providers::OllamaEmbeddings.new("nomic-embed-text")

puts "== Configuration Ollama Locale =="
puts "Modèle chat       : #{model.model} (#{model.base_url})"
puts "Modèle embeddings : #{embeddings.model} (#{embeddings.base_url})"

prompt = LangChain::Core::PromptTemplate.from_template("Donne 3 bonnes raisons d'apprendre {sujet} :")
chain = prompt | model | LangChain::Core::StringOutputParser.new

puts "\nPour exécuter localement :"
puts %(chain.invoke({"sujet" => "le langage Crystal"}))
