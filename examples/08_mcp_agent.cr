require "../src/langchain"

# Exemple 8 : Intégration d'outils distants ou système via Model Context Protocol (MCP).

puts "== Connexion à un serveur MCP (Model Context Protocol) =="
puts <<-TEXT
Le client MCP de langchain.cr se branche sur n'importe quel serveur conforme
à la spécification MCP via Stdio (processus fils) ou via flux IO.

Exemple d'utilisation avec un serveur stdio :

  # 1. Démarrer le client MCP (ex: serveur de fichiers ou base sqlite)
  client = LangChain::MCP::Client.stdio("npx", ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"])

  # 2. Découverte automatique des outils exposés par le serveur
  mcp_tools = client.list_tools
  puts "Outils découverts : \#{mcp_tools.map(&.name).join(", ")}"

  # 3. Enregistrement direct dans le registre de langchain.cr
  registry = LangChain::Core::ToolRegistry.new
  mcp_tools.each { |tool| registry.register(tool) }

  # 4. Association à l'agent autonome
  agent = LangChain::Agents::ToolCallingAgent.new(
    model: model,
    tools: registry
  )

  # 5. Résolution autonome par l'agent via les outils MCP
  reponse = agent.run("Liste les fichiers présents dans /tmp et résume leur contenu.")
  puts reponse.content

  # 6. Clôture propre des flux et du processus
  client.close
TEXT
