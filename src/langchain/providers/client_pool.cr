require "http/client"

module LangChain::Providers
  # Pool of persistent HTTP connections (keep-alive) with a retry policy
  # shared by all providers.
  #
  # - A bounded channel of clients; an **exclusive** checkout per fiber via
  #   `with_client` (an `HTTP::Client` is not safe for concurrent use).
  # - Connection replaced if a request fails (suspect state).
  # - Retries on 429/500/502/503/504: exponential backoff + jitter,
  #   honoring the `Retry-After` header (capped at `MAX_RETRY_DELAY`).
  #   `max_retries` counts RETRY attempts: `max_retries: 3`
  #   = at most 4 requests. After exhaustion, raises a typed error
  #   (`Errors::RateLimitError`, `Errors::APIError`, ...).
  class ClientPool
    # 408 (server-side timeout) and 529 (Anthropic `overloaded_error`) in
    # addition to the classic 429/5xx — like the official SDKs.
    RETRYABLE_STATUSES   = {408, 429, 500, 502, 503, 504, 529}
    DEFAULT_MAX_RETRIES  =       3
    DEFAULT_BASE_DELAY   = 0.5_f64
    RETRY_JITTER_SECONDS =    0.25
    # Cap on the wait between two attempts: a `Retry-After` of
    # several minutes would block the caller with no signal — beyond this, better
    # to fail fast (the typed error carries the status).
    MAX_RETRY_DELAY = 30.seconds

    getter base_url : URI

    def initialize(
      @base_url : URI,
      @pool_size : Int32 = 8,
      @timeout : Time::Span = 120.seconds,
      @max_retries : Int32 = DEFAULT_MAX_RETRIES,
      @connect_timeout : Time::Span = 15.seconds,
      @max_retry_delay : Time::Span = MAX_RETRY_DELAY,
    )
      # Lazy creation: clients are only instantiated on demand
      # (sequential use opens only ONE connection, unlike a
      # FIFO pre-fill that would alternate between the pool's clients).
      @idle = Channel(HTTP::Client).new(@pool_size)
      @created = Atomic(Int32).new(0)
      # `HTTP::Client.new(uri)` only keeps the host, port and TLS: the
      # PATH of `base_url` (`https://api.openai.com/v1`, `.../api/v1`)
      # would be lost. It therefore prefixes each request.
      @path_prefix = @base_url.path.rstrip('/')
    end

    # Full path of a request: `base_url` prefix + relative path
    # of the provider (`/v1` + `/chat/completions`).
    def request_path(path : String) : String
      "#{@path_prefix}#{path}"
    end

    # Checks out a client (blocks if the pool is exhausted), executes the block,
    # returns the client to the pool. On exception, the connection —
    # potentially corrupted — is closed and replaced.
    #
    # NB: block passed via `yield` (not captured) to allow the `yield`
    # of calling methods to pass through the forwarding chain. The
    # return is in an `ensure`: a `break` / `return` in the caller's block
    # (e.g. abandoning a `stream`) short-circuits the normal flow
    # AND the `rescue` — without `ensure`, the client would be lost and the
    # pool would exhaust until it blocks. Any abnormal exit (exception
    # or abandonment, potentially unconsumed response) replaces the
    # connection.
    def with_client(& : HTTP::Client -> T) forall T
      client = checkout
      completed = false
      begin
        result = yield client
        completed = true
        result
      ensure
        if completed
          @idle.send(client) # return the connection to the pool
        else
          client.close rescue nil
          @idle.send(build_client)
        end
      end
    end

    # Applies a maximum socket read/write delay to the CURRENT request
    # (`RunnableConfig#timeout` propagated by the providers). The client is
    # checked out exclusively: the mutation is safe, and the pool's timeouts
    # are systematically restored afterwards.
    private def with_request_timeout(client : HTTP::Client, timeout : Time::Span?, & : -> T) forall T
      return yield if timeout.nil?
      client.read_timeout = timeout
      client.write_timeout = timeout
      begin
        yield
      ensure
        client.read_timeout = @timeout
        client.write_timeout = @timeout
      end
    end

    # Non-streaming JSON POST, with retries and typed error raising.
    # `timeout`: maximum socket read/write delay for EACH attempt.
    def post_json(path : String, body : String, headers : HTTP::Headers,
                  max_retries : Int32 = @max_retries,
                  timeout : Time::Span? = nil) : HTTP::Client::Response
      attempt = 0
      loop do
        response = with_client do |client|
          with_request_timeout(client, timeout) do
            client.post(request_path(path), headers: headers, body: body)
          end
        end
        return response if response.status.success?

        attempt += 1
        if !retryable?(response) || attempt > max_retries
          raise_errors!(response, error_body(response))
        end
        sleep backoff_delay(response, attempt)
      end
    rescue ex : IO::TimeoutError
      raise Errors::TimeoutError.new("Timed out (#{(timeout || @timeout).total_seconds}s) on POST #{path}")
    end

    # Streaming (SSE) JSON POST. The block receives the response whose
    # `body_io` is read as it arrives. Retryable statuses are
    # consumed (body drained) then retried; any other error is raised
    # before the block is called. Block passed via `yield` (forwarding).
    # `timeout`: maximum delay between socket reads/writes (SSE stream:
    # a silence longer than `timeout` interrupts the stream).
    def post_stream(path : String, body : String, headers : HTTP::Headers,
                    max_retries : Int32 = @max_retries,
                    timeout : Time::Span? = nil,
                    & : HTTP::Client::Response -> T) : T forall T
      attempt = 0
      loop do
        retried = false
        delay = DEFAULT_BASE_DELAY.seconds
        result = with_client do |client|
          with_request_timeout(client, timeout) do
            client.post(request_path(path), headers: headers, body: body) do |response|
              if response.status.success?
                yield response
              elsif retryable?(response)
                attempt += 1
                body_text = error_body(response)
                if attempt > max_retries
                  raise_errors!(response, body_text)
                end
                delay = backoff_delay(response, attempt)
                retried = true
                nil
              else
                raise_errors!(response, error_body(response))
              end
            end
          end
        end

        unless retried
          return result.as(T)
        end
        sleep delay
      end
    rescue ex : IO::TimeoutError
      raise Errors::TimeoutError.new("Timed out (#{(timeout || @timeout).total_seconds}s) on POST #{path} (stream)")
    end

    # Closes all idle connections in the pool (best effort).
    #
    # NB: after `close`, an in-flight request that would return its client to the
    # pool would raise `Channel::ClosedError` in its fiber — only call `close`
    # once all work has stopped.
    def close : Nil
      loop do
        client = select
        when c = @idle.receive
          c
        else
          nil
        end
        break if client.nil?
        client.close
      end
      @idle.close
    end

    # Returns an idle client, or creates a new one if the `pool_size`
    # cap has not been reached, or blocks waiting for a return.
    #
    # NB: `receive?` would block on an empty open channel; the non-blocking
    # attempt goes through a `select` with an `else` branch.
    private def checkout : HTTP::Client
      select
      when client = @idle.receive
        return client
      else
        # no idle client immediately available
      end

      loop do
        current = @created.get
        return @idle.receive if current >= @pool_size # pool full: wait
        if @created.compare_and_set(current, current + 1)
          return build_client
        end
      end
    end

    private def retryable?(response : HTTP::Client::Response) : Bool
      RETRYABLE_STATUSES.includes?(response.status_code)
    end

    private def raise_errors!(response : HTTP::Client::Response, body : String) : Nil
      case response.status_code
      when 401, 403 then raise Errors::AuthenticationError.new(response.status_code, body)
      when 429      then raise Errors::RateLimitError.new(response.status_code, body)
      else               raise Errors::APIError.new(response.status_code, body)
      end
    end

    # `Retry-After` (seconds) if present, otherwise exponential backoff + jitter.
    private def backoff_delay(response : HTTP::Client::Response, attempt : Int32) : Time::Span
      delay = if retry_after = response.headers["Retry-After"]?.try(&.to_f?)
                retry_after.seconds
              else
                (DEFAULT_BASE_DELAY * (2 ** (attempt - 1)) + rand(0.0..RETRY_JITTER_SECONDS)).seconds
              end
      {delay, @max_retry_delay}.min
    end

    private def error_body(response : HTTP::Client::Response) : String
      if io = response.body_io?
        io.gets_to_end
      else
        response.body
      end
    end

    private def build_client : HTTP::Client
      client = HTTP::Client.new(@base_url)
      client.connect_timeout = @connect_timeout
      client.read_timeout = @timeout
      client
    end
  end
end
