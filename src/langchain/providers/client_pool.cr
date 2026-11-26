require "http/client"

module LangChain::Providers
  # Pool de connexions HTTP persistantes (keep-alive) avec politique de
  # retries partagée par tous les fournisseurs.
  #
  # - Un canal borné de clients ; un emprunt **exclusif** par fiber via
  #   `with_client` (un `HTTP::Client` n'est pas sûr en usage concurrent).
  # - Connexion remplacée si une requête échoue (état douteux).
  # - Retries sur 429/500/502/503/504 : backoff exponentiel + jitter,
  #   respect de l'en-tête `Retry-After` (plafonné à `MAX_RETRY_DELAY`).
  #   `max_retries` compte les NOUVELLES tentatives : `max_retries: 3`
  #   = 4 requêtes au plus. Après épuisement, levée d'une erreur typée
  #   (`Errors::RateLimitError`, `Errors::APIError`, ...).
  class ClientPool
    # 408 (timeout côté serveur) et 529 (Anthropic `overloaded_error`) en
    # plus des 429/5xx classiques — comme les SDK officiels.
    RETRYABLE_STATUSES   = {408, 429, 500, 502, 503, 504, 529}
    DEFAULT_MAX_RETRIES  =       3
    DEFAULT_BASE_DELAY   = 0.5_f64
    RETRY_JITTER_SECONDS =    0.25
    # Plafond d'attente entre deux tentatives : un `Retry-After` de
    # plusieurs minutes bloquerait l'appelant sans signal — au-delà, mieux
    # vaut échouer vite (l'erreur typée porte le statut).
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
      # Création paresseuse : les clients ne sont instanciés qu'à la demande
      # (un usage séquentiel n'ouvre qu'UNE connexion, contrairement à un
      # pré-remplissage FIFO qui alternerait entre les clients du pool).
      @idle = Channel(HTTP::Client).new(@pool_size)
      @created = Atomic(Int32).new(0)
      # `HTTP::Client.new(uri)` ne garde que l'hôte, le port et TLS : le
      # CHEMIN de `base_url` (`https://api.openai.com/v1`, `.../api/v1`)
      # serait perdu. Il préfixe donc chaque requête.
      @path_prefix = @base_url.path.rstrip('/')
    end

    # Chemin complet d'une requête : préfixe de `base_url` + chemin relatif
    # du fournisseur (`/v1` + `/chat/completions`).
    def request_path(path : String) : String
      "#{@path_prefix}#{path}"
    end

    # Emprunte un client (bloque si le pool est épuisé), exécute le bloc,
    # remet le client au pool. En cas d'exception, la connexion —
    # potentiellement corrompue — est fermée et remplacée.
    #
    # NB : bloc transmis par `yield` (non capturé) pour autoriser le `yield`
    # des méthodes appelantes à travers la chaîne de forwarding. La
    # restitution est dans un `ensure` : un `break` / `return` dans le bloc
    # de l'appelant (ex. abandon d'un `stream`) court-circuite le flot
    # normal ET le `rescue` — sans `ensure`, le client serait perdu et le
    # pool s'épuiserait jusqu'au blocage. Toute sortie anormale (exception
    # ou abandon, réponse potentiellement non consommée) remplace la
    # connexion.
    def with_client(& : HTTP::Client -> T) forall T
      client = checkout
      completed = false
      begin
        result = yield client
        completed = true
        result
      ensure
        if completed
          @idle.send(client) # rend la connexion au pool
        else
          client.close rescue nil
          @idle.send(build_client)
        end
      end
    end

    # Applique un délai max de lecture/écriture socket à LA requête en cours
    # (`RunnableConfig#timeout` propagé par les providers). Le client est
    # emprunté en exclusivité : la mutation est sûre, et les délais du pool
    # sont restaurés systématiquement ensuite.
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

    # POST JSON non streamant, avec retries et levée d'erreur typée.
    # `timeout` : délai max de lecture/écriture socket pour CHAQUE tentative.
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
      raise Errors::TimeoutError.new("Délai dépassé (#{(timeout || @timeout).total_seconds}s) sur POST #{path}")
    end

    # POST JSON streamant (SSE). Le bloc reçoit la réponse dont le
    # `body_io` se lit au fil de l'eau. Les statuts retryables sont
    # consommés (corps vidé) puis retentis ; toute autre erreur est levée
    # avant l'appel au bloc. Bloc transmis par `yield` (forwarding).
    # `timeout` : délai max entre lectures/écritures socket (flux SSE :
    # un silence plus long que `timeout` interrompt le flux).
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
      raise Errors::TimeoutError.new("Délai dépassé (#{(timeout || @timeout).total_seconds}s) sur POST #{path} (stream)")
    end

    # Ferme toutes les connexions inactives du pool (au mieux — best effort).
    #
    # NB : après `close`, une requête en cours qui rendrait son client au
    # pool lèverait `Channel::ClosedError` dans sa fiber — n'appelez `close`
    # qu'une fois tout le travail arrêté.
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

    # Retourne un client inactif, ou en crée un nouveau si le plafond
    # `pool_size` n'est pas atteint, ou bloque en attendant un retour.
    #
    # NB : `receive?` bloquerait sur un canal vide ouvert ; la tentative
    # non bloquante passe par un `select` avec branche `else`.
    private def checkout : HTTP::Client
      select
      when client = @idle.receive
        return client
      else
        # aucun client inactif immédiatement disponible
      end

      loop do
        current = @created.get
        return @idle.receive if current >= @pool_size # pool plein : attendre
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

    # `Retry-After` (secondes) si présent, sinon backoff exponentiel + jitter.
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
