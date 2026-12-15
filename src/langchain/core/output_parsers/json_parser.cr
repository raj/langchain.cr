module LangChain::Core
  # Typed JSON parser: deserializes the response content into `T`
  # (struct or class including `JSON::Serializable`).
  #
  # Tolerates Markdown fences (` ```json ... ``` `) and JSON drowned in
  # verbose text (objects AND arrays, via `JsonSanitizer`); raises
  # `Errors::OutputParserError` otherwise.
  class JsonOutputParser(T) < BaseOutputParser(T)
    def parse(text : String) : T
      T.from_json(JsonSanitizer.extract(text))
    rescue ex : JSON::ParseException
      raise Errors::OutputParserError.new("Non-JSON-compliant response: #{ex.message}")
    end
  end
end
