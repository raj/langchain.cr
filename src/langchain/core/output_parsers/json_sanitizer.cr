module LangChain::Core
  # Assainissement partagé des réponses des modèles, utilisé par
  # `JsonOutputParser` et `StructuredOutputRunnable` :
  #
  # - retire les clôtures Markdown (```json ... ```, avec ou sans tag) ;
  # - isole le fragment JSON si la réponse est noyée dans du texte prolixe :
  #   la structure retenue est celle qui s'ouvre EN PREMIER (`{` ou `[`),
  #   jusqu'à son délimiteur fermant le plus à droite — un tableau d'objets
  #   `[{...}, {...}]` reste ainsi un tableau.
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
      object = span(cleaned, '{', '}')
      array = span(cleaned, '[', ']')
      chosen = if object && array
                 object[0] < array[0] ? object : array
               else
                 object || array
               end
      chosen ? cleaned[chosen[0]..chosen[1]] : cleaned
    end

    # Bornes `{premier ouvrant, dernier fermant}` si elles forment un intervalle.
    private def self.span(text : String, open : Char, close : Char) : Tuple(Int32, Int32)?
      start = text.index(open)
      finish = text.rindex(close)
      {start, finish} if start && finish && start < finish
    end
  end
end
