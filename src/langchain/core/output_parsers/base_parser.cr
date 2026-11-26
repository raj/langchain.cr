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

    # Les parsers consomment les flux de fragments du protocole delta
    # (cf. `Runnable#chunk_consumer?`).
    def chunk_consumer? : Bool
      true
    end

    # Consommateur du protocole delta de `Chain#stream` : parse un FLUX de
    # fragments du modèle au fil de l'eau.
    #
    # Défaut (JSON et parsers typés) : agrège les fragments puis UNE
    # émission finale (un JSON partiel ne se parse pas). Les erreurs de
    # parsing sont normalisées par `parse` (`OutputParserError`) ; un flux
    # interrompu (canal fermé prématurément) livre un agrégat partiel —
    # les deltas déjà émis chez le consommateur restent valides.
    def consume_into(channel : Channel(AIMessageChunk), config : RunnableConfig?,
                     sink : Proc(T, Nil)) : Nil
      aggregated = begin
        drain(channel)
      ensure
        channel.close # interruption : libère le producteur
      end
      sink.call(parse(aggregated.content))
    end

    # Agrège un canal de fragments en un AIMessageChunk fusionné
    # (concaténation du contenu — cf. `AIMessageChunk#+`).
    private def drain(channel : Channel(AIMessageChunk)) : AIMessageChunk
      full = channel.receive?
      return AIMessageChunk.new("") unless full
      while (chunk = channel.receive?)
        full = full + chunk
      end
      full
    end
  end
end
