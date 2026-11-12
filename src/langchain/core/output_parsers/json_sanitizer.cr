module LangChain::Core
  # Assainissement partagé des réponses des modèles, utilisé par
  # `JsonOutputParser` et `StructuredOutputRunnable` :
  #
  # - retire les clôtures Markdown (```json ... ```, avec ou sans tag) ;
  # - isole le premier objet `{...}` OU tableau `[...]` complet si le JSON
  #   est noyé dans du texte prolixe.
  module JsonSanitizer
    # Retire les clôtures Markdown encadrant la réponse.
    def self.strip_fences(raw : String) : String
      cleaned = raw.strip
      if cleaned.starts_with?("```")
        cleaned = cleaned.sub(/^```[a-zA-Z]*\s*/, "").sub(/```\s*$/, "")
      end
      cleaned
    end

    # Retourne le fragment JSON exploitable (objet ou tableau) de la réponse.
    def self.extract(raw : String) : String
      cleaned = strip_fences(raw)
      if (start = cleaned.index('{')) && (finish = cleaned.rindex('}')) && start < finish
        cleaned = cleaned[start..finish]
      elsif (start = cleaned.index('[')) && (finish = cleaned.rindex(']')) && start < finish
        cleaned = cleaned[start..finish]
      end
      cleaned
    end
  end
end
