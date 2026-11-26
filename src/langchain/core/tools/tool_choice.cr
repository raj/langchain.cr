module LangChain::Core
  # Politique d'appel d'outils transmise au modèle (`bind_tools`).
  #
  # | Variante    | OpenAI                          | Anthropic               |
  # |-------------|---------------------------------|-------------------------|
  # | `Auto`      | `"auto"` (défaut des APIs)      | `{"type":"auto"}`       |
  # | `None`      | `"none"`                        | `{"type":"none"}` (outils conservés) |
  # | `Required`  | `"required"`                    | `{"type":"any"}`        |
  # | `Tool(name)`| fonction précise forcée         | `{"type":"tool","name"}`|
  #
  # Le flag `disable_parallel_tool_use` borne chaque tour à UN SEUL appel
  # d'outil (OpenAI : `"parallel_tool_calls": false` top-level ; Anthropic :
  # champ `disable_parallel_tool_use` dans l'objet `tool_choice`).
  #
  # ```
  # model.bind_tools(tools, ToolChoice.required)
  # model.bind_tools(tools, ToolChoice.tool("get_weather"))
  # # au plus un appel d'outil par tour :
  # model.bind_tools(tools, ToolChoice.auto(disable_parallel_tool_use: true))
  # ```
  #
  # NB : `None` côté Anthropic n'a pas d'équivalent API — l'adaptateur
  # n'envoie alors tout simplement pas les outils. Désactiver le parallélisme
  # exige d'exprimer explicitement le choix (`.auto(...)` est l'orthographe
  # « comportement par défaut + un seul appel »).
  struct ToolChoice
    enum Kind
      Auto     # le modèle décide d'appeler ou non (défaut)
      None     # appels d'outils interdits
      Required # au moins un appel d'outil obligatoire
      Tool     # un outil précis est forcé
    end

    getter kind : Kind
    getter tool_name : String? # requis si `Kind::Tool`
    getter disable_parallel_tool_use : Bool

    def initialize(@kind : Kind, @tool_name : String? = nil,
                   disable_parallel_tool_use : Bool = false)
      if @kind.tool? && @tool_name.nil?
        raise ArgumentError.new(
          "ToolChoice::Tool exige un nom d'outil (ToolChoice.tool(\"nom\"))"
        )
      end
      if @kind.tool? && (name = @tool_name) && name.empty?
        raise ArgumentError.new("ToolChoice::Tool exige un nom d'outil non vide")
      end
      if @kind.none? && disable_parallel_tool_use
        raise ArgumentError.new(
          "ToolChoice::None interdit tout appel d'outil : disable_parallel_tool_use est contradictoire"
        )
      end
      @disable_parallel_tool_use = disable_parallel_tool_use
    end

    def self.auto(*, disable_parallel_tool_use : Bool = false) : self
      new(Kind::Auto, disable_parallel_tool_use: disable_parallel_tool_use)
    end

    def self.none : self
      new(Kind::None)
    end

    def self.required(*, disable_parallel_tool_use : Bool = false) : self
      new(Kind::Required, disable_parallel_tool_use: disable_parallel_tool_use)
    end

    def self.tool(name : String, *, disable_parallel_tool_use : Bool = false) : self
      new(Kind::Tool, name, disable_parallel_tool_use: disable_parallel_tool_use)
    end

    def auto? : Bool
      @kind.auto?
    end

    def none? : Bool
      @kind.none?
    end

    def required? : Bool
      @kind.required?
    end

    def tool? : Bool
      @kind.tool?
    end
  end
end
