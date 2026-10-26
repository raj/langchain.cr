module LangChain::Core
  # Parser identité : retourne le contenu textuel de la réponse tel quel.
  class StringOutputParser < BaseOutputParser(String)
    def parse(text : String) : String
      text
    end
  end
end
