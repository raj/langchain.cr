require "../src/langchain"

# Example 8: Integrating remote or system tools via the Model Context Protocol (MCP).

puts "== Connecting to an MCP (Model Context Protocol) server =="
puts <<-TEXT
The langchain.cr MCP client plugs into any server compliant with
the MCP specification via Stdio (child process) or via IO streams.

Example using a stdio server:

  # 1. Start the MCP client (e.g. a file server or an sqlite database)
  client = LangChain::MCP::Client.stdio("npx", ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"])

  # 2. Automatically discover the tools exposed by the server
  mcp_tools = client.list_tools
  puts "Discovered tools: \#{mcp_tools.map(&.name).join(", ")}"

  # 3. Register them directly in langchain.cr's registry
  registry = LangChain::Core::ToolRegistry.new
  mcp_tools.each { |tool| registry.register(tool) }

  # 4. Attach them to the autonomous agent
  agent = LangChain::Agents::ToolCallingAgent.new(
    model: model,
    tools: registry
  )

  # 5. Autonomous resolution by the agent via the MCP tools
  response = agent.run("List the files in /tmp and summarize their contents.")
  puts response.content

  # 6. Cleanly close the streams and the process
  client.close
TEXT
