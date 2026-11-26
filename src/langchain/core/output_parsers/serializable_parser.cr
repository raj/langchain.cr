module LangChain::Core
  # Extraction d'objets métier fortement typés depuis la réponse d'un
  # modèle, composable en fin de chaîne LCEL :
  #
  # ```
  # structured = StructuredOutputRunnable(WeatherReport).new(model)
  # chain = prompt | structured
  # report = chain.invoke({"ville" => "Paris"})
  # ```
  #
  # ## Deux modes
  #
  # - **prompt** (défaut, `native: false`) : injection d'une instruction
  #   système « réponse STRICTEMENT JSON » puis assainissement via
  #   `JsonSanitizer` — fonctionne avec TOUS les modèles (y compris sans
  #   support API des sorties structurées).
  # - **natif** (`native: true`) : contrainte déléguée à l'API via
  #   `with_response_format(ResponseFormat.for(T))` (constrained decoding :
  #   JSON garanti conforme au schéma). Le type `T` doit inclure
  #   `WithJsonSchema` (vérifié à la compilation) et le modèle doit
  #   implémenter `with_response_format` (OpenAI-compatible, Anthropic).
  #   `JsonSanitizer` reste appliqué en ceinture de sécurité.
  #
  # ## Réparation automatique
  #
  # Quand le parsing de la réponse échoue, l'échec n'est pas levé
  # immédiatement : la réponse fautive et l'erreur de parsing sont
  # réinjectées au modèle pour une nouvelle tentative (pattern
  # « OutputFixingParser » de LangChain.py). Le paramètre
  # `repair_attempts` borne le nombre de réinjections ; `0` désactive
  # la réparation (échec dès la première réponse invalide). À
  # l'épuisement du budget, une `Errors::OutputParserError` est levée,
  # portant la cause du dernier échec.
  class StructuredOutputRunnable(T)
    include Runnable(PromptValue, T)

    def initialize(@model : BaseChatModel, @native : Bool = false, @repair_attempts : Int32 = 2)
      if @repair_attempts < 0
        raise ArgumentError.new("repair_attempts doit être positif ou nul (reçu : #{@repair_attempts})")
      end
    end

    def invoke(input : PromptValue, config : RunnableConfig? = nil) : T
      messages = initial_messages(input)
      model = @native ? model_for_native : @model
      attempt = 0
      loop do
        response = model.invoke(ChatPromptValue.new(messages).as(PromptValue), config)
        begin
          return T.from_json(JsonSanitizer.extract(response.content))
        rescue ex : JSON::ParseException
          # Budget épuisé : on lève en portant la cause du dernier échec.
          if attempt >= @repair_attempts
            raise Errors::OutputParserError.new(
              "La réponse du modèle n'est pas un #{T} valide après #{attempt + 1} tentative(s) : #{ex.message}")
          end
          # Réinjection : la réponse fautive, puis le feedback de parsing.
          messages << AIMessage.new(response.content).as(Message)
          messages << HumanMessage.new(repair_message(ex)).as(Message)
          attempt += 1
        end
      end
    end

    # Messages initiaux : instruction système en mode prompt, entrée
    # telle quelle en mode natif (le JSON est garanti par l'API). Toujours
    # une COPIE : la boucle de réparation y ajoute des messages, qui ne
    # doivent pas fuir dans le prompt de l'appelant.
    private def initial_messages(input : PromptValue) : Array(Message)
      return input.to_messages.dup if @native
      prompt_system = SystemMessage.new(
        "Vous devez répondre STRICTEMENT avec un objet JSON conforme sans aucun formatage Markdown."
      )
      ([prompt_system.as(Message)] + input.to_messages)
    end

    # Feedback de réparation : la cause exacte de l'échec, complétée du
    # schéma attendu quand `T` l'expose.
    private def repair_message(ex : JSON::ParseException) : String
      text = "Votre réponse n'est pas un #{T} valide : #{ex.message}. " \
             "Répondez de nouveau STRICTEMENT avec un objet JSON conforme, sans aucun formatage Markdown."
      {% if T < ::LangChain::Core::WithJsonSchema %}
        text += " Schéma attendu : #{T.json_schema.to_json}"
      {% end %}
      text
    end

    # Mode natif : contrainte API sur une copie du modèle. La garde
    # macro garantit que le mode prompt reste compilable pour un `T` sans
    # `WithJsonSchema` (l'erreur n'apparaît que si `native: true` est utilisé).
    private def model_for_native : BaseChatModel
      {% if T < ::LangChain::Core::WithJsonSchema %}
        @model.with_response_format(ResponseFormat.for(T))
      {% else %}
        raise ArgumentError.new(
          "#{T} doit inclure LangChain::Core::WithJsonSchema pour StructuredOutputRunnable(#{T}, native: true)")
      {% end %}
    end
  end
end
