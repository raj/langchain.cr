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

module LangChain::Providers
  # Erreur signalée DANS un flux SSE au statut HTTP 200 (le statut est déjà
  # parti quand l'incident survient) : Anthropic émet un événement
  # `{"type":"error","error":{"type":"overloaded_error",...}}`, OpenAI et
  # compatibles un payload `{"error":{"message":...,"type":...}}`. Ignorer
  # ces événements livrerait une réponse TRONQUÉE comme un succès — on lève
  # l'erreur typée correspondante (statut HTTP équivalent du type).
  module StreamErrors
    # Type d'erreur fournisseur → statut HTTP équivalent.
    STATUS_BY_TYPE = {
      "invalid_request_error" => 400,
      "authentication_error"  => 401,
      "permission_error"      => 403,
      "not_found_error"       => 404,
      "request_too_large"     => 413,
      "rate_limit_error"      => 429,
      "rate_limit_exceeded"   => 429,
      "insufficient_quota"    => 429,
      "api_error"             => 500,
      "server_error"          => 500,
      "overloaded_error"      => 529,
    }

    # Lève l'erreur typée si `event` porte une erreur : objet `error`
    # (OpenAI, Anthropic) ou simple chaîne `{"error": "..."}` (serveurs de
    # type Ollama natif, proxys) — ignorée, elle ferait passer une réponse
    # tronquée pour un succès.
    def self.raise_if_error!(event : JSON::Any) : Nil
      return unless error = event["error"]?
      return if error.raw.nil?
      if message = error.as_s?
        raise Errors::APIError.new(500, "Erreur en cours de flux : #{message}")
      end
      details = error.as_h? || return
      type = details["type"]?.try(&.as_s?) || details["code"]?.try(&.as_s?)
      message = details["message"]?.try(&.as_s?) || error.to_json
      status = type.try { |t| STATUS_BY_TYPE[t]? } || 500
      text = "Erreur en cours de flux#{type ? " (#{type})" : ""} : #{message}"
      case status
      when 401, 403 then raise Errors::AuthenticationError.new(status, text)
      when 429      then raise Errors::RateLimitError.new(status, text)
      else               raise Errors::APIError.new(status, text)
      end
    end
  end
end
