module LangChain::Core
  # Contrat LCEL des modèles de langage : `Runnable(PromptValue, AIMessage)`.
  #
  # `Input` = `PromptValue` (le type abstrait) — les générics Crystal étant
  # invariants, c'est ce contrat qui permet à `prompt | model | parser` de
  # compiler (cf. implementation.md §2.4). L'appel direct avec une liste de
  # messages reste disponible via la surcharge de commodité.
  abstract class BaseChatModel
    include Runnable(PromptValue, AIMessage)

    # Le contrat LCEL : l'entrée est un PromptValue (String ou Chat).
    abstract def invoke(input : PromptValue, config : RunnableConfig? = nil) : AIMessage

    # Commodité (hors contrat LCEL) : accepte directement une liste de messages.
    # Annoter les littéraux : `[msg] of Message` (générics invariants).
    def invoke(input : Array(Message), config : RunnableConfig? = nil) : AIMessage
      invoke(ChatPromptValue.new(input).as(PromptValue), config)
    end

    # Streaming par bloc (itérateur avec yield). Retourne l'`AIMessage`
    # complet reconstitué à l'issue du flux.
    abstract def stream(messages : Array(Message), &block : AIMessageChunk ->) : AIMessage

    # Streaming via Channel Crystal (CSP) : producteur/consommateur découplés.
    # Le canal est fermé à la fin du flux.
    def stream_channel(messages : Array(Message)) : Channel(AIMessageChunk)
      channel = Channel(AIMessageChunk).new
      spawn do
        begin
          stream(messages) do |chunk|
            channel.send(chunk)
          end
        ensure
          channel.close
        end
      end
      channel
    end

    # Association d'outils (retourne une copie liée aux outils).
    abstract def bind_tools(tools : Array(Tool)) : BaseChatModel
  end
end
