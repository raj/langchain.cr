module LangChain::Core
  # Politique d'appel d'outils transmise au modèle (`bind_tools`).
  #
  # | Variante    | OpenAI                          | Anthropic               |
  # |-------------|---------------------------------|-------------------------|
  # | `Auto`      | `"auto"` (défaut des APIs)      | `{"type":"auto"}`       |
  # | `None`      | `"none"`                        | outils omis du payload  |
  # | `Required`  | `"required"`                    | `{"type":"any"}`        |
  # | `Tool(name)`| fonction précise forcée         | `{"type":"tool","name"}`|
  #
  # ```
  # model.bind_tools(tools, ToolChoice.required)
  # model.bind_tools(tools, ToolChoice.tool("get_weather"))
  # ```
  #
  # NB : `None` côté Anthropic n'a pas d'équivalent API — l'adaptateur
  # n'envoie alors tout simplement pas les outils.
  struct ToolChoice
    enum Kind
      Auto      # le modèle décide d'appeler ou non (défaut)
      None      # appels d'outils interdits
      Required  # au moins un appel d'outil obligatoire
      Tool      # un outil précis est forcé
    end

    getter kind : Kind
    getter tool_name : String? # requis si `Kind::Tool`

    def initialize(@kind : Kind, @tool_name : String? = nil)
      if @kind.tool? && @tool_name.nil?
        raise ArgumentError.new(
          "ToolChoice::Tool exige un nom d'outil (ToolChoice.tool(\"nom\"))"
        )
      end
      if @kind.tool? && (name = @tool_name) && name.empty?
        raise ArgumentError.new("ToolChoice::Tool exige un nom d'outil non vide")
      end
    end

    def self.auto : self
      new(Kind::Auto)
    end

    def self.none : self
      new(Kind::None)
    end

    def self.required : self
      new(Kind::Required)
    end

    def self.tool(name : String) : self
      new(Kind::Tool, name)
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
