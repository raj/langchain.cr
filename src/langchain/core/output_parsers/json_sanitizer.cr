module LangChain::Core
  # Shared sanitization of model responses, used by
  # `JsonOutputParser` and `StructuredOutputRunnable`:
  #
  # - strips Markdown fences (```json ... ```, with or without a tag);
  # - isolates the JSON fragment if the response is drowned in verbose text:
  #   the retained structure is the one opening FIRST (`{` or `[`),
  #   up to its rightmost closing delimiter — an array of objects
  #   `[{...}, {...}]` thus remains an array.
  module JsonSanitizer
    # Strips the Markdown fences surrounding the response.
    def self.strip_fences(raw : String) : String
      cleaned = raw.strip
      if cleaned.starts_with?("```")
        cleaned = cleaned.sub(/^```[a-zA-Z]*\s*/, "").sub(/```\s*$/, "")
      end
      cleaned
    end

    # Returns the usable JSON fragment (object or array) of the response.
    def self.extract(raw : String) : String
      cleaned = strip_fences(raw)
      object = span(cleaned, '{', '}')
      array = span(cleaned, '[', ']')
      chosen = if object && array
                 object[0] < array[0] ? object : array
               else
                 object || array
               end
      chosen ? cleaned[chosen[0]..chosen[1]] : cleaned
    end

    # Bounds `{first opening, last closing}` if they form an interval.
    private def self.span(text : String, open : Char, close : Char) : Tuple(Int32, Int32)?
      start = text.index(open)
      finish = text.rindex(close)
      {start, finish} if start && finish && start < finish
    end
  end
end
