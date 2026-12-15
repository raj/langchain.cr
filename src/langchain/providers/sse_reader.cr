module LangChain::Providers
  # Parsing of SSE streams (`text/event-stream`).
  #
  # Only keeps `data:` lines — the space after the colon is
  # OPTIONAL per the SSE specification (`data:{...}` is accepted).
  # `event:`, `id:`, `retry:` lines and comments (`: ...`) are
  # ignored; CRLF line endings are tolerated; the
  # `data: [DONE]` marker terminates the stream without being emitted.
  #
  # NB: each `data:` is emitted as a standalone payload — multi-line
  # events (several `data:` aggregated by a blank line) are not
  # used by the OpenAI/Anthropic APIs and are therefore not aggregated.
  # Works for OpenAI (and compatible endpoints) and for Anthropic (whose
  # event type is found in the `data` payload).
  module SSEReader
    def self.each_event(io : IO, &block : String ->)
      io.each_line do |line|
        line = line.chomp('\r') # CRLF
        next if line.empty?
        next if line.starts_with?(':') # SSE comment
        next unless line.starts_with?("data:")
        payload = line[5..]
        payload = payload[1..] if payload.starts_with?(' ') # optional space
        next if payload.empty?
        next if payload == "[DONE]"
        yield payload
      end
    end
  end
end

module LangChain::Providers
  # Error reported INSIDE an SSE stream at HTTP status 200 (the status is already
  # sent when the incident occurs): Anthropic emits an event
  # `{"type":"error","error":{"type":"overloaded_error",...}}`, OpenAI and
  # compatible endpoints a payload `{"error":{"message":...,"type":...}}`. Ignoring
  # these events would deliver a TRUNCATED response as a success — raise
  # the corresponding typed error (equivalent HTTP status of the type).
  module StreamErrors
    # Provider error type → equivalent HTTP status.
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

    # Raises the typed error if `event` carries an error: `error` object
    # (OpenAI, Anthropic) or plain string `{"error": "..."}` (native-Ollama-type servers,
    # proxies) — ignored, it would make a truncated
    # response pass as a success.
    def self.raise_if_error!(event : JSON::Any) : Nil
      return unless error = event["error"]?
      return if error.raw.nil?
      if message = error.as_s?
        raise Errors::APIError.new(500, "Error during stream: #{message}")
      end
      details = error.as_h? || return
      type = details["type"]?.try(&.as_s?) || details["code"]?.try(&.as_s?)
      message = details["message"]?.try(&.as_s?) || error.to_json
      status = type.try { |t| STATUS_BY_TYPE[t]? } || 500
      text = "Error during stream#{type ? " (#{type})" : ""}: #{message}"
      case status
      when 401, 403 then raise Errors::AuthenticationError.new(status, text)
      when 429      then raise Errors::RateLimitError.new(status, text)
      else               raise Errors::APIError.new(status, text)
      end
    end
  end
end
