module LangChain::Core
  # Base des output parsers : consomme un `AIMessage` (fin de chaîne LCEL
  # `prompt | model | parser`) et extrait une valeur typée via `parse`.
  abstract class BaseOutputParser(T)
    include Runnable(AIMessage, T)

    def invoke(input : AIMessage, config : RunnableConfig? = nil) : T
      parse(input.content)
    end

    # Parse le texte brut de la réponse du modèle.
    abstract def parse(text : String) : T
  end
end
