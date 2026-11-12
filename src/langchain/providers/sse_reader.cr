module LangChain::Providers
  # Parsing des flux SSE (`text/event-stream`).
  #
  # Ne retient que les lignes `data:` — l'espace après les deux-points est
  # OPTIONNEL conformément à la spécification SSE (`data:{...}` est accepté).
  # Les lignes `event:`, `id:`, `retry:` et les commentaires (`: ...`) sont
  # ignorées ; les fins de ligne CRLF sont tolérées ; le marqueur
  # `data: [DONE]` termine le flux sans être émis.
  #
  # NB : chaque `data:` est émis comme payload autonome — les événements
  # multi-lignes (plusieurs `data:` agrégés par ligne vide) ne sont pas
  # utilisés par les APIs OpenAI/Anthropic et ne sont donc pas agrégés.
  # Fonctionne pour OpenAI (et compatibles) et pour Anthropic (dont le type
  # d'événement se retrouve dans le payload `data`).
  module SSEReader
    def self.each_event(io : IO, &block : String ->)
      io.each_line do |line|
        line = line.chomp('\r') # CRLF
        next if line.empty?
        next if line.starts_with?(':') # commentaire SSE
        next unless line.starts_with?("data:")
        payload = line[5..]
        payload = payload[1..] if payload.starts_with?(' ') # espace optionnel
        next if payload.empty?
        next if payload == "[DONE]"
        yield payload
      end
    end
  end
end
