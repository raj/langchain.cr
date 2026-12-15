# `langchain.cr` — An idiomatic, typed implementation of LangChain in Crystal.
#
# Composable LCEL pipeline (`prompt | model | parser`), polymorphic messages,
# parameterized prompts and output parsers — all verified at compile time.
#
# See `implementation.md` for the complete technical blueprint.

# Version
require "json"
require "./langchain/version"

# Errors
require "./langchain/errors"

# Core: messages
require "./langchain/core/message_role"
require "./langchain/core/token_usage"
require "./langchain/core/tool_call"
require "./langchain/core/message"

# Core: tools (base contract + typed DSL + registry + tool_choice policy)
require "./langchain/core/tools/base_tool"
require "./langchain/core/tools/tool_choice"
require "./langchain/core/tools/json_schema"
require "./langchain/core/tools/typed_tool"
require "./langchain/core/tools/tool_registry"
require "./langchain/core/tools/dsl"

# Core: runnables (LCEL)
require "./langchain/core/runnables/callbacks"
require "./langchain/core/runnables/config"
require "./langchain/core/runnables/chunk_channel"
require "./langchain/core/runnables/runnable"
require "./langchain/core/runnables/chain"
require "./langchain/core/runnables/lambda"

# Core: output format constraint (JSON mode / structured outputs)
require "./langchain/core/response_format"

# Core: prompts and models
require "./langchain/core/prompt_value"
require "./langchain/core/language_models/base_chat_model"
require "./langchain/core/prompts/prompt_template"
require "./langchain/core/prompts/chat_prompt_template"

# Core: documents
require "./langchain/core/documents/document"

# Core: output parsers
require "./langchain/core/output_parsers/base_parser"
require "./langchain/core/output_parsers/string_parser"
require "./langchain/core/output_parsers/json_sanitizer"
require "./langchain/core/output_parsers/json_parser"
require "./langchain/core/output_parsers/serializable_parser"

# RAG: embeddings, text splitters, vector stores, retrievers
require "./langchain/rag/embeddings/base_embeddings"
require "./langchain/rag/text_splitters/base_splitter"
require "./langchain/rag/text_splitters/character_splitter"
require "./langchain/rag/text_splitters/recursive_splitter"
require "./langchain/rag/text_splitters/markdown_splitter"
require "./langchain/rag/vector_stores/math_utils"
require "./langchain/rag/vector_stores/base_vector_store"
require "./langchain/rag/vector_stores/in_memory_vector_store"
require "./langchain/rag/retrievers/vector_retriever"

# Providers
require "./langchain/providers/client_pool"
require "./langchain/providers/sse_reader"
require "./langchain/providers/streaming_tool_accumulator"
require "./langchain/providers/openai_compatible/client"
require "./langchain/providers/openai_compatible/chat_model"
require "./langchain/providers/openai_compatible/embeddings"
require "./langchain/providers/openai/chat_model"
require "./langchain/providers/openai/embeddings"
require "./langchain/providers/ollama/chat_model"
require "./langchain/providers/ollama/embeddings"
require "./langchain/providers/anthropic/chat_model"

# Memory (chat history)
require "./langchain/memory/base_chat_history"
require "./langchain/memory/in_memory_chat_history"
require "./langchain/memory/window_buffer_memory"
require "./langchain/memory/file_chat_history"

# Autonomous agents & executors
require "./langchain/agents/state"
require "./langchain/agents/middleware"
require "./langchain/agents/stream_event"
require "./langchain/agents/tool_calling_agent"
require "./langchain/agents/agent_executor"

# Model Context Protocol (MCP)
require "./langchain/mcp/types"
require "./langchain/mcp/tool_adapter"
require "./langchain/mcp/client"

module LangChain
end

# Alias for compliance with the shard name (`langchain`).
alias Langchain = LangChain
