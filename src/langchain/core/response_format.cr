module LangChain::Core
  # Contrainte de format de sortie demandée à l'API (`with_response_format`).
  #
  # | Variante     | OpenAI (`response_format`)          | Anthropic (`output_config.format`) |
  # |--------------|-------------------------------------|------------------------------------|
  # | `Text`       | rien (défaut)                       | rien (défaut)                      |
  # | `JsonObject` | `{"type":"json_object"}` (JSON mode)| **non supporté** → ArgumentError  |
  # | `JsonSchema` | `json_schema` (Structured Outputs)  | `{"type":"json_schema","schema"}`  |
  #
  # ```
  # model.with_response_format(ResponseFormat.json_object)
  # model.with_response_format(ResponseFormat.json_schema(schema))
  # model.with_response_format(ResponseFormat.for(MyArgs)) # WithJsonSchema
  # ```
  #
  # NB (OpenAI JSON mode) : l'API exige que le mot « JSON » apparaisse dans
  # les messages — c'est à l'appelant de le garantir (le message système de
  # `StructuredOutputRunnable` le contient déjà).
  #
  # NB (schémas stricts) : les deux APIs en mode schéma exigent
  # `additionalProperties: false` et TOUS les champs dans `required`. Pour
  # un schéma issu de `ResponseFormat.for(T)`, le générateur produit ce
  # format directement (mode strict) ET exprime l'optionnalité fidèlement :
  # nilables et champs à valeur par défaut émettent `type: [T, "null"]`
  # (`from_json` accepte `null` dans les deux cas), les champs purs restent
  # à type concret. Pour un schéma BRUT (passé à `json_schema`),
  # `JsonSchemaStrictifier` fait ce qu'il peut a posteriori : champs tous
  # requis, mais l'optionnalité par union null est alors à votre charge.
  struct ResponseFormat
    enum Kind
      Text       # pas de contrainte (défaut des APIs)
      JsonObject # JSON valide quelconque (JSON mode OpenAI)
      JsonSchema # schéma précis (Structured Outputs OpenAI / output_config)
    end

    getter kind : Kind
    getter schema : JSON::Any? # requis si `Kind::JsonSchema`
    getter schema_name : String
    getter strict : Bool

    def initialize(@kind : Kind, @schema : JSON::Any? = nil,
                   @schema_name : String = "response", @strict : Bool = true)
      if @kind.json_schema? && @schema.nil?
        raise ArgumentError.new(
          "ResponseFormat::JsonSchema exige un schéma (ResponseFormat.json_schema(schema) ou .for(T))"
        )
      end
    end

    def self.text : self
      new(Kind::Text)
    end

    def self.json_object : self
      new(Kind::JsonObject)
    end

    def self.json_schema(schema : JSON::Any, *, name : String = "response",
                         strict : Bool = true) : self
      new(Kind::JsonSchema, schema, name, strict)
    end

    # Factory adossée à un type incluant `WithJsonSchema` (vérifié à la
    # compilation) : le schéma est celui que le type génère déjà pour les
    # outils. Le nom par défaut est le type en snake_case.
    #
    # En `strict` (défaut), le schéma est généré en MODE STRICT
    # (`json_schema(strict: true)`) : tous les champs requis, nilables et
    # champs à défaut en union `type: [T, "null"]` (optionnalité fidèle aux
    # capacités de `from_json`), `additionalProperties: false` — la
    # re-strictification par `JsonSchemaStrictifier` est idempotente.
    def self.for(type : T.class, *, name : String? = nil,
                 strict : Bool = true) : self forall T
      {% unless T < ::LangChain::Core::WithJsonSchema %}
        {{ raise "#{T} doit inclure LangChain::Core::WithJsonSchema pour ResponseFormat.for(#{T}) — self.json_schema manquant" }}
      {% end %}
      json_schema({{ T }}.json_schema(strict: strict),
        name: name || sanitize_schema_name({{ T.stringify.underscore }}), strict: strict)
    end

    # Nom de schéma conforme aux APIs (OpenAI : `^[a-zA-Z0-9_-]{1,64}$`) :
    # `my_app::weather(int32)` → `my_app_weather_int32`.
    def self.sanitize_schema_name(type_name : String) : String
      cleaned = type_name.gsub(/[^a-zA-Z0-9_-]+/, "_").strip('_')
      cleaned = "response" if cleaned.empty?
      cleaned[0, 64]
    end

    def text? : Bool
      @kind.text?
    end

    def json_object? : Bool
      @kind.json_object?
    end

    def json_schema? : Bool
      @kind.json_schema?
    end
  end

  # Met un JSON Schema au format exigé par les sorties structurées
  # (OpenAI `strict: true` et Anthropic `output_config.format`) :
  #
  # - chaque nœud `{"type": "object"}` déclarant des `properties` reçoit
  #   `additionalProperties: false` ;
  # - `required` est complété avec TOUTES les clés de `properties`.
  #
  # Le parcours est récursif : `properties`, `items`, définitions
  # réutilisables (`$defs`, `definitions` — cibles des `$ref`) et
  # combinateurs (`anyOf`, `oneOf`, `allOf`) ; un nœud dont le `type` est
  # une union contenant `"object"` (`["object", "null"]`) est traité comme
  # un objet. L'optionnalité des champs reste exprimée par les unions
  # `type: [T, "null"]` que génère `WithJsonSchema` en mode strict.
  module JsonSchemaStrictifier
    def self.strictify(schema : JSON::Any) : JSON::Any
      transform(schema)
    end

    private def self.transform(node : JSON::Any) : JSON::Any
      case raw = node.raw
      when Hash(String, JSON::Any)
        hash = raw.dup
        # schéma d'éléments de tableau : `{"type":"array","items":{...}}`
        if items = hash["items"]?
          hash["items"] = transform(items)
        end
        # définitions nommées (cibles de `$ref`)
        {"$defs", "definitions"}.each do |key|
          if defs = hash[key]?.try(&.as_h?)
            hash[key] = JSON::Any.new(defs.map { |name, sub| {name, transform(sub)} }.to_h)
          end
        end
        # combinateurs : chaque branche est un schéma à part entière
        {"anyOf", "oneOf", "allOf"}.each do |key|
          if branches = hash[key]?.try(&.as_a?)
            hash[key] = JSON::Any.new(branches.map { |branch| transform(branch) })
          end
        end
        if object_type?(hash["type"]?)
          if properties = hash["properties"]?.try(&.as_h?)
            hash["properties"] = JSON::Any.new(
              properties.map { |key, sub| {key, transform(sub)} }.to_h
            )
            hash["additionalProperties"] = JSON::Any.new(false)
            hash["required"] = JSON::Any.new(
              properties.keys.map { |key| JSON::Any.new(key) }
            )
          end
        end
        JSON::Any.new(hash)
      else
        node
      end
    end

    # `"object"` ou union de types contenant `"object"`.
    private def self.object_type?(type : JSON::Any?) : Bool
      return false unless type
      if name = type.as_s?
        name == "object"
      else
        !!type.as_a?.try(&.any? { |member| member.as_s? == "object" })
      end
    end

    # Forme « à omission » du strict tool use Anthropic : optionnalité par
    # CLÉ ABSENTE (`required` partiel), sans unions de types — exactement
    # la forme des exemples officiels (les tableaux de types n'étant pas
    # listés dans le sous-ensemble supporté). Réciproque fidèle du mode
    # strict du générateur :
    #
    # - `type: [T, "null"]` → `type: T`, et le champ sort de `required` ;
    # - `additionalProperties: false` garanti sur chaque objet (récursif).
    #
    # Sur un schéma brut sans unions, seuls les `additionalProperties`
    # sont ajoutés (`required` existant respecté). Les deux formes sont
    # fidèles à `from_json` (clé absente → nil/défaut, comme `null`).
    def self.omission_form(schema : JSON::Any) : JSON::Any
      omitted(schema)
    end

    private def self.omitted(node : JSON::Any) : JSON::Any
      case raw = node.raw
      when Hash(String, JSON::Any)
        hash = raw.dup
        # Réécriture de l'union du NŒUD courant D'ABORD : `["object","null"]`
        # doit devenir "object" avant le traitement objet (additionalProperties).
        if (type = hash["type"]?) && (union = type.as_a?)
          base = union.reject { |member| member.as_s? == "null" }
          hash["type"] = base.first if base.size == 1
          # Enum optionnel : le `null` ajouté par le mode strict disparaît
          # avec l'union (l'optionnalité passe par l'omission de la clé).
          if values = hash["enum"]?.try(&.as_a?)
            hash["enum"] = JSON::Any.new(values.reject { |value| value.raw.nil? })
          end
        end
        if items = hash["items"]?
          hash["items"] = omitted(items)
        end
        if properties = hash["properties"]?.try(&.as_h?)
          # Clés optionnelles détectées AVANT réécriture (union null).
          optional_keys = properties.select { |_, sub| null_union?(sub) }.keys
          hash["properties"] = JSON::Any.new(
            properties.map { |key, sub| {key, omitted(sub)} }.to_h
          )
          if hash["type"]?.try(&.as_s?) == "object"
            hash["additionalProperties"] = JSON::Any.new(false)
            if required = hash["required"]?.try(&.as_a?)
              hash["required"] = JSON::Any.new(
                required.reject { |field| optional_keys.includes?(field.as_s) }
              )
            end
          end
        end
        JSON::Any.new(hash)
      else
        node
      end
    end

    # `true` si le fragment est une union de types dont `null`
    # (optionnalité encodée par le générateur strict).
    private def self.null_union?(sub : JSON::Any) : Bool
      return false unless hash = sub.as_h?
      return false unless type = hash["type"]?
      return false unless union = type.as_a?
      union.any? { |member| member.as_s? == "null" }
    end
  end
end
