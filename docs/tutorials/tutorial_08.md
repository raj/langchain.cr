# Tutorial 8 — Remote tools via MCP (Model Context Protocol)

> **Goal**: plug an agent into tools exposed by an external MCP server (files, SQLite, web...).
> **Reference file**: [`examples/08_mcp_agent.cr`](../../examples/08_mcp_agent.cr)
> **Prerequisites**: Tutorial 5. A compliant MCP server (e.g. one of the `@modelcontextprotocol/*` reference servers).

---

## 1. What is MCP?

The **Model Context Protocol** standardizes how tools are exposed to LLMs:
a server (often a child process) declares its tools and runs them on demand,
over JSON-RPC 2.0 on stdio. `langchain.cr` ships a complete MCP client:

- `MCP::Client.stdio(command, args)` — spawns and drives a child server;
- `MCP::Client.new(in_io, out_io)` — connects to arbitrary streams
  (socket, memory, test doubles).

## 2. Automatic tool discovery

```crystal
require "json"

# 1. Start an MCP server (here: filesystem access within /tmp)
client = LangChain::MCP::Client.stdio(
  "npx", ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
)

# 2. Discovery: the server describes its tools, each becomes a Core::Tool
mcp_tools = client.list_tools
puts "Discovered tools: #{mcp_tools.map(&.name).join(", ")}"
# => Discovered tools: list_directory, read_file, write_file, ...
```

Each remote tool is wrapped by an `MCP::ToolAdapter`:

- `name` / `description` — taken from the server's definition;
- `parameters_schema` — the MCP `inputSchema`, forwarded as-is to the model;
- `call` — serializes arguments, invokes `tools/call` on the server, and
  returns the response content text (remote errors and `isError` results are
  converted to `Errors::ToolExecutionError` — inside an agent they are sent
  back to the model, see tutorial 5; `Errors::MCPError` transport failures
  propagate).

## 3. Plugging into an agent

```crystal
# 3. Register them directly in langchain.cr's registry
registry = LangChain::Core::ToolRegistry.new
mcp_tools.each { |tool| registry.register(tool) }

model = LangChain::Providers::OpenAIChatModel.new(
  "gpt-4o-mini", api_key: ENV["OPENAI_API_KEY"]
)

# 4. Attach them to the autonomous agent
agent = LangChain::Agents::ToolCallingAgent.new(model: model, tools: registry)

# 5. Autonomous resolution by the agent via the MCP tools
answer = agent.run("List the files in /tmp and summarize their contents.")
puts answer.content

# 6. Cleanly close the streams and the process
client.close
```

The agent has **no awareness** that the tools are remote: the ReAct loop
from tutorial 5 works identically whether tools are local Crystal classes
or MCP tools.

## 4. Under the hood

- On construction, the client performs the protocol handshake
  (`initialize` → `notifications/initialized`) — MCP servers reject
  requests before this exchange;
- responses are matched by `id`: server notifications (logs, progress) and
  late responses are ignored without shifting the exchanges;
- every read is bounded by a timeout (`MCPTimeoutError` if the server stays
  silent, 60 s by default, configurable); a SINGLE reader fiber feeds a
  channel, so after a timeout the late response is simply ignored and the
  client stays in sync;
- server-initiated requests are answered: `ping` (keep-alive), "method not
  found" for capabilities not advertised (`roots/list`, `sampling/...`) —
  never mistaken for the awaited response;
- `list_tools` follows pagination (`nextCursor`);
- JSON-RPC requests (`tools/list`, `tools/call`) are sent with an atomic
  incremental `id`, guarded by a mutex (multi-fiber safe);
- definitions are parsed through `MCP::ToolDefinition` (mapping
  `inputSchema` → `input_schema`);
- `Client.close` closes the streams, terminates the child process and waits
  for it (no zombie); a pending request is unblocked (`MCPError`) — always
  call it when done.

## 5. Suggested MCP servers to try

| Server | Brings to the agent |
|---|---|
| `@modelcontextprotocol/server-filesystem` | file read/write |
| `@modelcontextprotocol/server-sqlite` | SQL queries on a database |
| `@modelcontextprotocol/server-memory` | persistent knowledge graph |

⚠️ **Security**: an MCP agent can act on your machine (files, databases).
Limit the blast radius (dedicated directory, throwaway database) and
inspect tool descriptions before registering them. The middlewares from
tutorial 5 (`before_step`) let you audit every call before execution.

**Previous**: [Tutorial 7](tutorial_07.md) · **Back to README**: [README.md](../../README.md)
