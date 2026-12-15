# Tutorial 1 — Simple chat with a language model

> **Goal**: send a conversation to an LLM and get its answer back.
> **Reference file**: [`examples/01_simple_chat.cr`](../../examples/01_simple_chat.cr)
> **Prerequisites**: Crystal ≥ 1.18. An `OPENAI_API_KEY` for live network calls (otherwise a demo mode is displayed).

```bash
export OPENAI_API_KEY=sk-...
crystal run examples/01_simple_chat.cr
```

---

## 1. The core concept: messages

Every LLM dialogue is a list of typed messages, one per role:

| Crystal type | Serialized role | Usage |
|---|---|---|
| `Core::SystemMessage` | `system` | general instructions, guardrails |
| `Core::HumanMessage` | `user` | what the user says |
| `Core::AIMessage` | `assistant` | model responses |
| `Core::ToolMessage` | `tool` | tool results (tutorial 5) |

These four structs inherit from the abstract type `Core::Message`.

## 2. The code, step by step

### Instantiate a model

```crystal
model = LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini", api_key: api_key)
```

`OpenAIChatModel` is an `OpenAICompatibleChatModel` preconfigured for
`https://api.openai.com/v1`. Under the hood: a keep-alive connection pool,
automatic retries on 408/429/5xx/529 errors (`max_retries: 3` = up to 3 new
attempts, i.e. 4 requests; `Retry-After` honored but capped at 30 s) and
typed error classes.

`temperature`, `max_tokens`, `top_p` and `stop` are only sent when you set
them — otherwise the provider default applies (o-series / gpt-5 reasoning
models reject a forced temperature). `OpenAIChatModel` sends `max_tokens`
under the `max_completion_tokens` key OpenAI expects; compatible endpoints
(Ollama, vLLM, Groq...) keep `max_tokens`.

### Build the conversation

```crystal
messages = [
  LangChain::Core::SystemMessage.new("You are a concise and accurate assistant."),
  LangChain::Core::HumanMessage.new("Explain the philosophy of the Crystal language in 2 sentences."),
] of LangChain::Core::Message
```

⚠️ **Typing pitfall**: an array literal is typed after its concrete elements
(here `Array(SystemMessage) | Array(HumanMessage)`). Crystal generics are
**invariant** — you must annotate `of LangChain::Core::Message` to get an
`Array(Message)`.

### Invoke and read the response

```crystal
response = model.invoke(messages)
puts "\nModel response:"
puts response.content

if usage = response.usage
  puts "\nToken usage:"
  puts "  Prompt     : #{usage.prompt_tokens}"
  puts "  Completion : #{usage.completion_tokens}"
  puts "  Total      : #{usage.total_tokens}"
end
```

`invoke` returns a `Core::AIMessage` carrying:
- `content` — the response text;
- `tool_calls` — the tool calls requested (empty here, see tutorial 5);
- `usage` — the token consumption reported by the provider
  (`prompt_tokens`, `completion_tokens`, `total_tokens`).

## 3. Expected output

```
== Direct calls with gpt-4o-mini ==

Model response:
Crystal aims to offer Ruby's readability with the performance of a compiled
language: familiar syntax, static typing checked at compile time.

Token usage:
  Prompt     : 31
  Completion : 28
  Total      : 59
```

## 4. Going further

- **Other providers**: `OpenAICompatibleChatModel.new(model, base_url: "https://openrouter.ai/api/v1")` for OpenRouter/DeepSeek/Groq/vLLM; `AnthropicChatModel` for the Messages API; `OllamaChatModel` locally (tutorial 6).
- **No key yet**: the example's demo mode prints the configuration without any network call.
- **Errors**: `Errors::AuthenticationError` (401), `Errors::RateLimitError` (429 after retries), `Errors::APIError` (other statuses) — all inherit from `Errors::Error`.

**Next**: [Tutorial 2 — streaming](tutorial_02.md)
