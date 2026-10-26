module LangChain::Providers
  # Parsing des flux SSE (`text/event-stream`).
  #
  # Ne retient que les lignes `data: ...` (les lignes `event:`, `id:` et les
  # commentaires sont ignorés) ; le marqueur `data: [DONE]` termine le flux
  # sans être émis. Fonctionne pour OpenAI (et compatibles) et pour Anthropic
  # (dont le type d'événement se retrouve dans le payload `data`).
  module SSEReader
    def self.each_event(io : IO, &block : String ->)
      io.each_line do |line|
        line = line.strip
        next if line.empty?
        if line.starts_with?("data: ")
          payload = line[6..]
          next if payload == "[DONE]"
          yield payload
        end
      end
    end
  end
end
