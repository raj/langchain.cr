module LangChain::Core
  # Extraction d'objets métier fortement typés depuis la réponse d'un
  # modèle, composable en fin de chaîne LCEL :
  #
  # ```
  # structured = StructuredOutputRunnable(WeatherReport).new(model)
  # chain = prompt | structured
  # report = chain.invoke({"ville" => "Paris"})
  # ```
  class StructuredOutputRunnable(T)
    include Runnable(PromptValue, T)

    def initialize(@model : BaseChatModel)
    end

    def invoke(input : PromptValue, config : RunnableConfig? = nil) : T
      prompt_system = SystemMessage.new(
        "Vous devez répondre STRICTEMENT avec un objet JSON conforme sans aucun formatage Markdown."
      )
      all_messages = ([prompt_system.as(Message)] + input.to_messages)
      ai_response = @model.invoke(ChatPromptValue.new(all_messages).as(PromptValue), config)

      T.from_json(sanitize(ai_response.content))
    rescue ex : JSON::ParseException
      raise Errors::OutputParserError.new(
        "La réponse du modèle n'est pas un #{T} valide : #{ex.message}")
    end

    # Retire les clôtures Markdown (avec ou sans tag `json`) et isole le
    # premier objet JSON complet si le modèle a encadré sa réponse de texte.
    private def sanitize(raw : String) : String
      cleaned = raw.strip
      if cleaned.starts_with?("```")
        cleaned = cleaned.sub(/^```[a-zA-Z]*\s*/, "").sub(/```\s*$/, "")
      end
      if (start = cleaned.index('{')) && (finish = cleaned.rindex('}')) && start < finish
        cleaned = cleaned[start..finish]
      end
      cleaned
    end
  end
end
