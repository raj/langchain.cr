module LangChain::Core
  # Canal de fragments `AIMessageChunk` PORTEUR D'ERREUR — transport du
  # streaming (`BaseChatModel#stream_channel`, protocole delta de
  # `Chain#stream`).
  #
  # Un flux qui échoue dans la fiber productrice ne peut pas lever chez le
  # consommateur (la relancer dans la fiber tuerait le process) : le
  # producteur mémorise l'exception puis ferme le canal (`fail`). Le
  # consommateur reçoit d'abord tous les fragments déjà émis, puis
  # l'exception d'ORIGINE est relancée à la fin du flux, là où `receive?`
  # aurait retourné `nil` — un échec n'est plus confondu avec une fin
  # normale.
  #
  # Sous-classe de `Channel(AIMessageChunk)` : les signatures publiques
  # (`Channel(AIMessageChunk)`) et les boucles `while chunk = ch.receive?`
  # restent inchangées.
  #
  # NB : l'erreur n'est pas visible via `select` (actions internes du
  # canal) — seulement via `receive` / `receive?`.
  class ChunkChannel < Channel(AIMessageChunk)
    @error : Exception?

    # Exception ayant interrompu le flux (`nil` si fin normale ou en cours).
    def error : Exception?
      @error
    end

    # Ferme le canal en mémorisant la cause de l'échec.
    def fail(ex : Exception) : Nil
      @error = ex
      close
    end

    # Fragment suivant ; `nil` en fin de flux normale ; RELANCE l'exception
    # du producteur si le flux a échoué.
    def receive? : AIMessageChunk?
      chunk = super
      if chunk.nil? && (ex = @error)
        raise ex
      end
      chunk
    end

    # Comme `Channel#receive`, mais relance l'erreur du producteur plutôt
    # que `Channel::ClosedError`.
    def receive : AIMessageChunk
      receive? || raise ClosedError.new
    end
  end
end
