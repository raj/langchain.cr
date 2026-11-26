module LangChain::Core
  # Parser identité : retourne le contenu textuel de la réponse tel quel.
  class StringOutputParser < BaseOutputParser(String)
    def parse(text : String) : String
      text
    end

    # Delta : chaque fragment du flux est émis immédiatement — dans une
    # chaîne `prompt | model | parser`, le consommateur reçoit les tokens
    # du modèle au fil de l'eau (vrais deltas, pas une émission unique).
    def consume_into(channel : Channel(AIMessageChunk), config : RunnableConfig?,
                     sink : Proc(String, Nil)) : Nil
      while (chunk = channel.receive?)
        content = chunk.content
        sink.call(content) unless content.empty?
      end
    ensure
      # Puits interrompu (exception) : fermer libère la fiber productrice
      # (cf. `BaseChatModel#stream_channel`) et sa connexion HTTP.
      channel.close
    end
  end
end
