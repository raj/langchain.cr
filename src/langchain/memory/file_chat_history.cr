require "json"

module LangChain::Memory
  # Conversation history persisted in a JSON file — single
  # source of truth, ATOMIC rewrite on every mutation.
  #
  # ```
  # history = FileChatHistory.new("chat.json") # loads if present
  # history.add_user_message("Hello")          # persists immediately
  # # ... process restart ...
  # history = FileChatHistory.new("chat.json") # recovers everything
  # ```
  #
  # ## Semantics
  # - MISSING file at construction → empty history (legitimate first
  #   launch, no error);
  # - CORRUPTED file → `Errors::PersistenceError` carrying the path —
  #   no silent data loss;
  # - `window : Int32?` — the file keeps EVERYTHING, `messages` exposes only
  #   the last `window` messages (persist wide, consume narrow);
  # - `clear` empties the messages AND rewrites `[]` to the file;
  # - TRANSACTIONAL: a mutation whose write fails
  #   (`PersistenceError`) is not applied in memory either — memory
  #   always reflects the file;
  # - `to_json` exports the FULL history (not the windowed view):
  #   `from_json(to_json)` is lossless;
  # - atomic write (temporary + `File.rename`, atomic on POSIX
  #   same filesystem): a crash mid-write never corrupts
  #   the previous file;
  # - multi-fiber safety (mutex); INTER-process usage not guaranteed
  #   (no file lock).
  #
  # ## Non-goals
  # SQLite/Redis variants (companion shards on this same pattern),
  # multi-session per file, append JSONL format (windowing and
  # `clear` would require rewrites anyway, and the single-array
  # format reuses the polymorphic JSON round-trip as-is).
  class FileChatHistory < BaseChatHistory
    @messages : Array(Core::Message)
    @mutex = Mutex.new

    # Temporary counter (uniqueness within a process; the pid isolates
    # concurrent processes — inter-process usage not guaranteed).
    TMP_COUNTER = Atomic(UInt64).new(0)

    getter path : String
    getter window : Int32?

    def initialize(@path : String, @window : Int32? = nil)
      if window = @window
        if window < 1
          raise ArgumentError.new("window must be at least 1 (got: #{window})")
        end
      end
      @messages = load
    end

    # Windowed view if `window` is configured — the file keeps everything.
    # Returns a COPY read under lock: the caller can neither mutate
    # internal state (unpersisted) nor observe a concurrent mutation.
    def messages : Array(Core::Message)
      @mutex.synchronize do
        if window = @window
          @messages.last(window)
        else
          @messages.dup
        end
      end
    end

    def add_message(message : Core::Message) : Nil
      commit { |current| current + [message] }
    end

    # Bulk add: ONE single file rewrite (not one per message).
    def add_messages(msgs : Array(Core::Message)) : Nil
      commit { |current| current + msgs }
    end

    # Export of the FULL history (the base contract serializes
    # `messages`, here windowed): `from_json(to_json)` loses nothing.
    def to_json : String
      @mutex.synchronize { @messages.to_json }
    end

    # Replaces the conversation in ONE atomic write: a failure (invalid JSON,
    # full disk) leaves the previous history intact, instead of
    # the base contract's `clear` + N `add_message` (N rewrites, partial state on
    # crash).
    def from_json(json : String) : self
      parsed = Array(Core::Message).from_json(json)
      commit { parsed }
      self
    end

    def clear : Nil
      commit { [] of Core::Message }
    end

    # Transactional mutation: the new state is computed on a COPY,
    # written, then only adopted — a write failure leaves memory and
    # file in the previous state.
    private def commit(& : Array(Core::Message) -> Array(Core::Message)) : Nil
      @mutex.synchronize do
        updated = yield @messages
        persist(updated)
        @messages = updated
      end
    end

    # --- Loading ---

    # Polymorphic reload (proven round-trip: subtypes, tool_calls,
    # usage — cf. Array(Message).from_json). Missing file → empty.
    private def load : Array(Core::Message)
      return [] of Core::Message unless File.exists?(@path)
      content = begin
        File.read(@path)
      rescue ex : IO::Error
        raise Errors::PersistenceError.new(
          "Unable to read history file #{@path}: #{ex.message}")
      end
      begin
        Array(Core::Message).from_json(content)
      rescue ex : JSON::ParseException | ArgumentError
        # ArgumentError: message without a "role" field (content corruption)
        raise Errors::PersistenceError.new(
          "Corrupted history file (#{@path}): #{ex.message}")
      end
    end

    # --- Persistence ---

    # Full ATOMIC rewrite: temporary in the SAME directory
    # (the rename must stay within the filesystem to be atomic) then
    # `File.rename`. At the scale of a conversation, the cost is
    # negligible — this is also what keeps the single format compatible
    # with the base contract's `to_json`/`from_json`.
    private def persist(messages : Array(Core::Message)) : Nil
      tmp = "#{@path}.tmp#{Process.pid}.#{TMP_COUNTER.add(1)}"
      begin
        File.write(tmp, messages.to_json)
        File.rename(tmp, @path)
      rescue ex : IO::Error
        File.delete(tmp) rescue nil
        raise Errors::PersistenceError.new(
          "Unable to write history file #{@path}: #{ex.message}")
      end
    end
  end
end
