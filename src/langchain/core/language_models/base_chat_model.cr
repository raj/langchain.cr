require "log"

module LangChain::Core
  # Contrat LCEL des modèles de langage : `Runnable(PromptValue, AIMessage)`.
  #
  # `Input` = `PromptValue` (le type abstrait) — les générics Crystal étant
  # invariants, c'est ce contrat qui permet à `prompt | model | parser` de
  # compiler (cf. implementation.md §2.4). L'appel direct avec une liste de
  # messages reste disponible via la surcharge de commodité.
  abstract class BaseChatModel
    include Runnable(PromptValue, AIMessage)

    class_getter logger : Log = Log.for("langchain.cr")

    # Le contrat LCEL : l'entrée est un PromptValue (String ou Chat).
    abstract def invoke(input : PromptValue, config : RunnableConfig? = nil) : AIMessage

    # Commodité (hors contrat LCEL) : accepte directement une liste de messages.
    # Annoter les littéraux : `[msg] of Message` (générics invariants).
    def invoke(input : Array(Message), config : RunnableConfig? = nil) : AIMessage
      invoke(ChatPromptValue.new(input).as(PromptValue), config)
    end

    # Streaming par bloc (itérateur avec yield). Retourne l'`AIMessage`
    # complet reconstitué à l'issue du flux (`usage` inclus quand le
    # fournisseur le rapporte). `config` : même rôle que pour `invoke`
    # (`timeout` appliqué entre deux lectures du flux).
    abstract def stream(messages : Array(Message), config : RunnableConfig? = nil,
                        &block : AIMessageChunk ->) : AIMessage

    # Streaming via Channel Crystal (CSP) : producteur/consommateur découplés.
    #
    # Le canal est bufferisé : un consommateur lent ne bloque pas immédiatement
    # la fiber productrice. En cas d'erreur du flux, l'exception n'est PAS
    # relancée dans la fiber (« Unhandled exception in spawn », cf. revue du
    # Sprint 0 sur batch) : elle est transmise au consommateur via
    # `ChunkChannel#fail` — les fragments déjà émis sont livrés, puis
    # `receive?` RELANCE l'exception d'origine en fin de flux (un échec
    # n'est jamais confondu avec une fin normale).
    #
    # Si le fournisseur rapporte la consommation, un fragment TERMINAL vide
    # portant `usage` est émis avant la fermeture (cf. `AIMessageChunk#usage`)
    # — le flux reste équivalent à l'`AIMessage` retourné par `stream`.
    #
    # ATTENTION : un consommateur qui abandonne un flux NON terminé doit
    # fermer le canal (`channel.close`) — faute de quoi la fiber productrice
    # reste bloquée en émission une fois le buffer plein.
    STREAM_CHANNEL_BUFFER = 32

    def stream_channel(messages : Array(Message),
                       config : RunnableConfig? = nil) : Channel(AIMessageChunk)
      channel = ChunkChannel.new(STREAM_CHANNEL_BUFFER)
      spawn do
        begin
          final = stream(messages, config) do |chunk|
            channel.send(chunk)
          end
          if usage = final.usage
            channel.send(AIMessageChunk.new("", usage: usage))
          end
          channel.close
        rescue Channel::ClosedError
          # Le consommateur a abandonné le flux (canal fermé de son côté).
        rescue ex
          BaseChatModel.logger.debug(exception: ex) { "stream_channel : flux interrompu, erreur transmise au consommateur" }
          channel.fail(ex)
        end
      end
      channel
    end

    # Pont LCEL → streaming natif (protocole producteur de `Chain#stream`) :
    # fragmente sous entrée `PromptValue` du contrat LCEL. Les chaînes
    # composées l'utilisent pour livrer les deltas du modèle à un
    # consommateur (`consume_channel`) — ex. `prompt | model | parser`.
    def stream_chunks_channel(input : PromptValue,
                              config : RunnableConfig? = nil) : Channel(AIMessageChunk)
      stream_channel(input.to_messages, config)
    end

    # Les modèles sont les producteurs de fragments du protocole delta
    # (cf. `Runnable#chunk_producer?`).
    def chunk_producer? : Bool
      true
    end

    # Association d'outils (retourne une copie liée aux outils).
    #
    # `tool_choice` contrôle la politique d'appel (`nil` = laisser le modèle
    # décider, comportement par défaut de l'API) :
    # `ToolChoice.auto / .none / .required / .tool("nom")`.
    abstract def bind_tools(tools : Array(Tool), tool_choice : ToolChoice? = nil) : BaseChatModel

    # Contrainte de format de sortie (retourne une copie liée au format).
    # Concret (et non abstrait) pour ne pas casser les modèles custom :
    # le contrat par défaut signale explicitement l'absence de support.
    def with_response_format(format : ResponseFormat) : BaseChatModel
      raise NotImplementedError.new(
        "#{self.class} ne supporte pas response_format (with_response_format)")
    end
  end
end
