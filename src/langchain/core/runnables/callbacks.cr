module LangChain::Core
  # Événement du cycle de vie LCEL, émis par les chaînes composées le long
  # de l'exécution (traçage, métriques, logging). NB : les événements
  # n'ont pas d'identifiant de corrélation — sous `batch` concurrent,
  # l'imbrication n'est pas réordonnançable (v1).
  struct RunnableEvent
    enum Kind
      Start # début d'exécution d'un runnable (input_repr disponible)
      End   # fin réussie (output_repr disponible)
      Error # échec — l'exception est propagée après émission
    end

    getter kind : Kind
    getter runnable : String # nom de classe du runnable exécuté
    getter tags : Array(String)
    getter metadata : Hash(String, String)
    getter input_repr : String?  # représentation de l'entrée (Start)
    getter output_repr : String? # représentation de la sortie (End)
    getter error : Exception?    # (Error)
    getter timestamp : Time

    def initialize(@kind : Kind, @runnable : String,
                   @tags : Array(String) = [] of String,
                   @metadata : Hash(String, String) = {} of String => String,
                   @input_repr : String? = nil, @output_repr : String? = nil,
                   @error : Exception? = nil)
      @timestamp = Time.utc
    end

    def start? : Bool
      @kind.start?
    end

    def end? : Bool
      @kind.end?
    end

    def error? : Bool
      @kind.error?
    end
  end

  # Gestionnaire de callbacks — `on_event` vide par défaut : n'implémentez
  # que ce qui vous intéresse.
  #
  # ```
  # class Timer < LangChain::Core::CallbackHandler
  #   def on_event(event)
  #     puts "#{event.timestamp} #{event.kind} #{event.runnable}"
  #   end
  # end
  # ```
  abstract class CallbackHandler
    def on_event(event : RunnableEvent) : Nil
    end
  end

  # Traçeur prêt à l'emploi : une ligne par événement sur STDOUT.
  class Tracer < CallbackHandler
    def on_event(event : RunnableEvent) : Nil
      payload = case event.kind
                when .start? then "in=#{event.input_repr.inspect}"
                when .end?   then "out=#{event.output_repr.inspect}"
                else              "error=#{event.error.try(&.message).inspect}"
                end
      puts "[#{event.timestamp.to_s("%H:%M:%S.%L")}] #{event.kind} #{event.runnable} #{payload}"
    end
  end
end
