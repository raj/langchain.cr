require "../src/langchain"

# Exemple 7 : Pipeline complet RAG (Retrieval-Augmented Generation) in-memory.

# Modèle d'embeddings simple pour démonstration autonome
class SimpleEmbeddings < LangChain::RAG::BaseEmbeddings
  def embed_documents(texts : Array(String)) : Array(Array(Float64))
    texts.map { |t| embed_query(t) }
  end

  def embed_query(text : String) : Array(Float64)
    # Vecteur d'apprentissage simplifié à 3 dimensions
    [
      text.size.to_f64,
      text.downcase.count("crystal").to_f64 * 10.0,
      text.downcase.count("compilateur").to_f64 * 10.0,
    ]
  end
end

puts "== 1. Découpage du texte source =="
document_text = <<-TEXT
Crystal est un langage de programmation à usage général.
Il propose une syntaxe grandement inspirée de Ruby, tout en étant compilé vers le code machine natif via LLVM.
Le typage est statique et vérifié à la compilation, éliminant les erreurs de type à l'exécution.
Grâce à ses fibres légères et ses canaux CSP, Crystal offre une excellente gestion de la concurrence.
TEXT

splitter = LangChain::RAG::RecursiveCharacterTextSplitter.new(chunk_size: 120, chunk_overlap: 20)
chunks = splitter.split_text(document_text)
docs = chunks.map { |content| LangChain::Core::Document.new(content) }
puts "#{docs.size} morceaux créés avec chunk_size=120 et chunk_overlap=20."

puts "\n== 2. Indexation dans le VectorStore in-memory =="
embeddings = SimpleEmbeddings.new
store = LangChain::RAG::InMemoryVectorStore.from_documents(docs, embeddings)
puts "#{store.size} entrées indexées."

puts "\n== 3. Recherche sémantique via le Retriever LCEL =="
retriever = store.as_retriever(k: 2)
resultats = retriever.invoke("syntaxe de Crystal et compilateur")

resultats.each_with_index do |doc, i|
  puts "\n[Extrait #{i + 1}]"
  puts doc.page_content
end
