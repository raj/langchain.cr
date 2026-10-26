module LangChain::RAG
  # Contrat commun des modèles de plongements sémantiques (embeddings).
  # Transforme du texte en vecteurs d'apprentissage (Array(Float64)).
  abstract class BaseEmbeddings
    # Vectorise une liste de documents (batch).
    abstract def embed_documents(texts : Array(String)) : Array(Array(Float64))

    # Vectorise une requête unitaire (ex: question de l'utilisateur).
    abstract def embed_query(text : String) : Array(Float64)
  end
end
