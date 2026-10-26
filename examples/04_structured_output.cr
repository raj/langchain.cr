require "../src/langchain"

# Exemple 4 : Extraction structurée et typée (Structured Output).
# Génération de JSON Schema à la compilation et désérialisation vers des types Crystal.

struct CharacterProfile
  include JSON::Serializable
  include LangChain::Core::WithJsonSchema

  getter name : String
  @[JSON::Field(description: "Âge approximatif en années")]
  getter age : Int32
  getter role : String
  getter skills : Array(String)
end

puts "== Schéma JSON Schema généré par WithJsonSchema =="
puts CharacterProfile.json_schema.to_pretty_json

model = LangChain::Providers::OpenAIChatModel.new(
  "gpt-4o-mini",
  api_key: ENV["OPENAI_API_KEY"]? || "dummy"
)

structured = LangChain::Core::StructuredOutputRunnable(CharacterProfile).new(model)
prompt = LangChain::Core::PromptTemplate.from_template("Extrais les informations de la fiche : {description}")
chain = prompt | structured

if ENV["OPENAI_API_KEY"]?
  bio = "Gaspard est un forgeron de 42 ans réputé pour sa maîtrise des alliages, de l'enclume et du soufflet."
  profile = chain.invoke({"description" => bio})

  puts "\n== Objet Crystal instancié =="
  puts "Nom   : #{profile.name}"
  puts "Âge   : #{profile.age} ans"
  puts "Rôle  : #{profile.role}"
  puts "Dons  : #{profile.skills.join(", ")}"
else
  puts "\n[Mode démo sans clé API] StructuredOutputRunnable prêt."
end
