module LangChain::RAG
  # Utilitaires mathématiques vectoriels (similarité cosinus, normes, produits scalaires).
  module MathUtils
    # Calcule la similarité cosinus entre deux vecteurs à virgule flottante.
    # Retourne une valeur dans l'intervalle [-1.0, 1.0] (1.0 pour des vecteurs colinéaires de même sens,
    # 0.0 pour des vecteurs orthogonaux).
    def self.cosine_similarity(vec_a : Array(Float64), vec_b : Array(Float64)) : Float64
      if vec_a.size != vec_b.size
        raise ArgumentError.new(
          "Les vecteurs doivent avoir la même dimension (#{vec_a.size} != #{vec_b.size})"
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
