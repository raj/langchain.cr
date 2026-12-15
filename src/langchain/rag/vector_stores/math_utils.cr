module LangChain::RAG
  # Vector math utilities (cosine similarity, norms, dot products).
  module MathUtils
    # Computes the cosine similarity between two floating-point vectors.
    # Returns a value in the interval [-1.0, 1.0] (1.0 for collinear vectors in the same direction,
    # 0.0 for orthogonal vectors).
    def self.cosine_similarity(vec_a : Array(Float64), vec_b : Array(Float64)) : Float64
      if vec_a.size != vec_b.size
        raise ArgumentError.new(
          "Vectors must have the same dimension (#{vec_a.size} != #{vec_b.size})"
        )
      end
      return 0.0 if vec_a.empty?

      dot_product = 0.0
      norm_a = 0.0
      norm_b = 0.0

      vec_a.each_with_index do |val_a, i|
        val_b = vec_b[i]
        dot_product += val_a * val_b
        norm_a += val_a * val_a
        norm_b += val_b * val_b
      end

      return 0.0 if norm_a == 0.0 || norm_b == 0.0

      dot_product / (Math.sqrt(norm_a) * Math.sqrt(norm_b))
    end
  end
end
