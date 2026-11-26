# `langchain.cr` — Implémentation idiomatique et typée de LangChain en Crystal.
#
# Pipeline LCEL composable (`prompt | model | parser`), messages polymorphes,
# prompts paramétrés et output parsers — le tout vérifié à la compilation.
#
# Consultez `implementation.md` pour le blueprint technique complet.

# Version
require "json"
require "./langchain/version"

# Erreurs
require "./langchain/errors"

# Cœur : messages
require "./langchain/core/message_role"
require "./langchain/core/token_usage"
require "./langchain/core/tool_call"
require "./langchain/core/message"

# Cœur : outils (contrat de base + DSL typé + registre + politique tool_choice)
require "./langchain/core/tools/base_tool"
require "./langchain/core/tools/tool_choice"
require "./langchain/core/tools/json_schema"
require "./langchain/core/tools/typed_tool"
require "./langchain/core/tools/tool_registry"
require "./langchain/core/tools/dsl"

# Cœur : runnables (LCEL)
require "./langchain/core/runnables/callbacks"
require "./langchain/core/runnables/config"
require "./langchain/core/runnables/chunk_channel"
require "./langchain/core/runnables/runnable"
require "./langchain/core/runnables/chain"
require "./langchain/core/runnables/lambda"

# Cœur : contrainte de format de sortie (JSON mode / sorties structurées)
require "./langchain/core/response_format"

# Cœur : prompts et modèles
require "./langchain/core/prompt_value"
require "./langchain/core/language_models/base_chat_model"
require "./langchain/core/prompts/prompt_template"
require "./langchain/core/prompts/chat_prompt_template"

# Cœur : documents
require "./langchain/core/documents/document"

# Cœur : output parsers
require "./langchain/core/output_parsers/base_parser"
require "./langchain/core/output_parsers/string_parser"
require "./langchain/core/output_parsers/json_sanitizer"
require "./langchain/core/output_parsers/json_parser"
require "./langchain/core/output_parsers/serializable_parser"

# RAG : embeddings, text splitters, vector stores, retrievers
require "./langchain/rag/embeddings/base_embeddings"
require "./langchain/rag/text_splitters/base_splitter"
require "./langchain/rag/text_splitters/character_splitter"
require "./langchain/rag/text_splitters/recursive_splitter"
require "./langchain/rag/text_splitters/markdown_splitter"
require "./langchain/rag/vector_stores/math_utils"
require "./langchain/rag/vector_stores/base_vector_store"
require "./langchain/rag/vector_stores/in_memory_vector_store"
require "./langchain/rag/retrievers/vector_retriever"

# Fournisseurs (providers)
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

# Mémoire (chat history)
require "./langchain/memory/base_chat_history"
require "./langchain/memory/in_memory_chat_history"
require "./langchain/memory/window_buffer_memory"
require "./langchain/memory/file_chat_history"

# Agents autonomes & exécuteurs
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

# Alias pour la conformité avec le nom du shard (`langchain`).
alias Langchain = LangChain
