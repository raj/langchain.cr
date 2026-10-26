module LangChain::Core
  # Parser JSON typé : désérialise le contenu de la réponse vers `T`
  # (struct ou class incluant `JSON::Serializable`).
  #
  # Tolère les clôtures Markdown (` ```json ... ``` `) et le JSON noyé dans
  # du texte prolix ; lève `Errors::OutputParserError` sinon.
  class JsonOutputParser(T) < BaseOutputParser(T)
    def parse(text : String) : T
      T.from_json(sanitize(text))
    rescue ex : JSON::ParseException
      raise Errors::OutputParserError.new("Réponse non conforme JSON : #{ex.message}")
    end

    private def sanitize(raw : String) : String
      cleaned = raw.strip
      if cleaned.starts_with?("```")
        cleaned = cleaned.sub(/^```[a-zA-Z]*\s*/, "").sub(/```\s*$/, "")
      end
      if (start = cleaned.index('{')) && (finish = cleaned.rindex('}')) && start < finish
        cleaned = cleaned[start..finish]
      elsif (start = cleaned.index('[')) && (finish = cleaned.rindex(']')) && start < finish
        cleaned = cleaned[start..finish]
      end
      cleaned
    end
  end
end
