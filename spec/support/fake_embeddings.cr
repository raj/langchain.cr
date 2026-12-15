# Fake, deterministic embeddings model for the RAG specs.
class FakeEmbeddings < LangChain::RAG::BaseEmbeddings
  getter mapping : Hash(String, Array(Float64))

  def initialize(@mapping : Hash(String, Array(Float64)) = Hash(String, Array(Float64)).new)
  end

  def embed_documents(texts : Array(String)) : Array(Array(Float64))
    texts.map { |text| embed_query(text) }
  end

  def embed_query(text : String) : Array(Float64)
    if vec = @mapping[text]?
      return vec
    end

    # Deterministic vectorization: 3D projection based on length and hash
    len = text.size.to_f64
    h = (text.hash & 0xFF).to_f64
    norm = Math.sqrt(len*len + h*h + 1.0)
    [len / norm, h / norm, 1.0 / norm]
  end
end
