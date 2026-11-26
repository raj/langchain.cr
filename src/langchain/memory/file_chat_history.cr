require "json"

module LangChain::Memory
  # Historique de conversation persisté dans un fichier JSON — source de
  # vérité unique, réécriture ATOMIQUE à chaque mutation.
  #
  # ```
  # history = FileChatHistory.new("chat.json") # charge si présent
  # history.add_user_message("Bonjour")        # persiste immédiatement
  # # ... redémarrage du process ...
  # history = FileChatHistory.new("chat.json") # retrouve tout
  # ```
  #
  # ## Sémantique
  # - fichier ABSENT à la construction → historique vide (premier
  #   lancement légitime, aucune erreur) ;
  # - fichier CORROMPU → `Errors::PersistenceError` portant le chemin —
  #   aucune perte de données silencieuse ;
  # - `window : Int32?` — le fichier garde TOUT, `messages` n'expose que
  #   les `window` derniers (persister large, consommer étroit) ;
  # - `clear` vide les messages ET réécrit `[]` dans le fichier ;
  # - TRANSACTIONNEL : une mutation dont l'écriture échoue
  #   (`PersistenceError`) n'est pas appliquée en mémoire non plus — la
  #   mémoire reflète toujours le fichier ;
  # - `to_json` exporte l'historique COMPLET (pas la vue fenêtrée) :
  #   `from_json(to_json)` est sans perte ;
  # - écriture atomique (temporaire + `File.rename`, atomique sur POSIX
  #   même système de fichiers) : un crash en pleine écriture ne corrompt
  #   jamais le fichier précédent ;
  # - sûreté multi-fibers (mutex) ; usage INTER-processus non garanti
  #   (aucun verrou fichier).
  #
  # ## Non-objectifs
  # Variantes SQLite/Redis (shards compagnons sur ce même pattern),
  # multi-sessions par fichier, format JSONL append (le fenêtrage et
  # `clear` imposeraient de toute façon des réécritures, et le format
  # tableau unique réutilise tel quel le round-trip JSON polymorphe).
  class FileChatHistory < BaseChatHistory
    @messages : Array(Core::Message)
    @mutex = Mutex.new

    # Compteur de temporaires (unicité intra-processus ; le pid isole
    # les process concurrents — usage inter-processus non garanti).
    TMP_COUNTER = Atomic(UInt64).new(0)

    getter path : String
    getter window : Int32?

    def initialize(@path : String, @window : Int32? = nil)
      if window = @window
        if window < 1
          raise ArgumentError.new("window doit être au moins égal à 1 (reçu : #{window})")
        end
      end
      @messages = load
    end

    # Vue fenêtrée si `window` est configuré — le fichier, lui, garde tout.
    # Retourne une COPIE lue sous verrou : l'appelant ne peut ni muter
    # l'état interne (non persisté) ni observer une mutation concurrente.
    def messages : Array(Core::Message)
      @mutex.synchronize do
        if window = @window
          @messages.last(window)
        else
          @messages.dup
        end
      end
    end

    def add_message(message : Core::Message) : Nil
      commit { |current| current + [message] }
    end

    # Ajout groupé : UNE seule réécriture du fichier (et non une par message).
    def add_messages(msgs : Array(Core::Message)) : Nil
      commit { |current| current + msgs }
    end

    # Export de l'historique COMPLET (le contrat de base sérialise
    # `messages`, ici fenêtré) : `from_json(to_json)` ne perd rien.
    def to_json : String
      @mutex.synchronize { @messages.to_json }
    end

    # Remplace la conversation en UNE écriture atomique : un échec (JSON
    # invalide, disque plein) laisse l'historique précédent intact, au lieu
    # du `clear` + N `add_message` (N réécritures, état partiel en cas de
    # crash) du contrat de base.
    def from_json(json : String) : self
      parsed = Array(Core::Message).from_json(json)
      commit { parsed }
      self
    end

    def clear : Nil
      commit { [] of Core::Message }
    end

    # Mutation transactionnelle : le nouvel état est calculé sur une COPIE,
    # écrit, puis seulement adopté — un échec d'écriture laisse mémoire et
    # fichier dans l'état précédent.
    private def commit(& : Array(Core::Message) -> Array(Core::Message)) : Nil
      @mutex.synchronize do
        updated = yield @messages
        persist(updated)
        @messages = updated
      end
    end

    # --- Chargement ---

    # Relecture polymorphe (round-trip éprouvé : sous-types, tool_calls,
    # usage — cf. Array(Message).from_json). Fichier absent → vide.
    private def load : Array(Core::Message)
      return [] of Core::Message unless File.exists?(@path)
      content = begin
        File.read(@path)
      rescue ex : IO::Error
        raise Errors::PersistenceError.new(
          "Lecture impossible du fichier d'historique #{@path} : #{ex.message}")
      end
      begin
        Array(Core::Message).from_json(content)
      rescue ex : JSON::ParseException | ArgumentError
        # ArgumentError : message sans champ "role" (corruption de contenu)
        raise Errors::PersistenceError.new(
          "Fichier d'historique corrompu (#{@path}) : #{ex.message}")
      end
    end

    # --- Persistance ---

    # Réécriture COMPLÈTE atomique : temporaire dans le MÊME répertoire
    # (le rename doit rester intra-filesystem pour être atomique) puis
    # `File.rename`. À l'échelle d'une conversation, le coût est
    # négligeable — c'est aussi ce qui garde le format unique compatible
    # avec `to_json`/`from_json` du contrat de base.
    private def persist(messages : Array(Core::Message)) : Nil
      tmp = "#{@path}.tmp#{Process.pid}.#{TMP_COUNTER.add(1)}"
      begin
        File.write(tmp, messages.to_json)
        File.rename(tmp, @path)
      rescue ex : IO::Error
        File.delete(tmp) rescue nil
        raise Errors::PersistenceError.new(
          "Écriture impossible du fichier d'historique #{@path} : #{ex.message}")
      end
    end
  end
end
