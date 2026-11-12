module LangChain::Core
  # Parser JSON typé : désérialise le contenu de la réponse vers `T`
  # (struct ou class incluant `JSON::Serializable`).
  #
  # Tolère les clôtures Markdown (` ```json ... ``` `) et le JSON noyé dans
  # du texte prolix (objets ET tableaux, via `JsonSanitizer`) ; lève
  # `Errors::OutputParserError` sinon.
  class JsonOutputParser(T) < BaseOutputParser(T)
    def parse(text : String) : T
      T.from_json(JsonSanitizer.extract(text))
    rescue ex : JSON::ParseException
      raise Errors::OutputParserError.new("Réponse non conforme JSON : #{ex.message}")
    end
  end
end
