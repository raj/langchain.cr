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
  class StructuredOutputRunnable(T)
    include Runnable(PromptValue, T)

    def initialize(@model : BaseChatModel, @native : Bool = false)
    end

    def invoke(input : PromptValue, config : RunnableConfig? = nil) : T
      ai_response = if @native
                      model_for_native.invoke(input, config)
                    else
                      invoke_with_prompt(input, config)
                    end
      T.from_json(JsonSanitizer.extract(ai_response.content))
    rescue ex : JSON::ParseException
      raise Errors::OutputParserError.new(
        "La réponse du modèle n'est pas un #{T} valide : #{ex.message}")
    end

    private def invoke_with_prompt(input : PromptValue, config : RunnableConfig?) : AIMessage
      prompt_system = SystemMessage.new(
        "Vous devez répondre STRICTEMENT avec un objet JSON conforme sans aucun formatage Markdown."
      )
      all_messages = ([prompt_system.as(Message)] + input.to_messages)
      @model.invoke(ChatPromptValue.new(all_messages).as(PromptValue), config)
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
