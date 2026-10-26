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

# Cœur : outils (contrat de base + DSL typé + registre)
require "./langchain/core/tools/base_tool"
require "./langchain/core/tools/json_schema"
require "./langchain/core/tools/typed_tool"
require "./langchain/core/tools/tool_registry"
require "./langchain/core/tools/dsl"

# Cœur : runnables (LCEL)
require "./langchain/core/runnables/config"
require "./langchain/core/runnables/runnable"
require "./langchain/core/runnables/chain"
require "./langchain/core/runnables/lambda"

# Cœur : prompts et modèles
require "./langchain/core/prompt_value"
require "./langchain/core/language_models/base_chat_model"
require "./langchain/core/prompts/prompt_template"
require "./langchain/core/prompts/chat_prompt_template"

# Cœur : output parsers
require "./langchain/core/output_parsers/base_parser"
require "./langchain/core/output_parsers/string_parser"
require "./langchain/core/output_parsers/json_parser"
require "./langchain/core/output_parsers/serializable_parser"

# Fournisseurs (providers)
require "./langchain/providers/client_pool"
require "./langchain/providers/sse_reader"
require "./langchain/providers/openai_compatible/client"
require "./langchain/providers/openai_compatible/chat_model"
require "./langchain/providers/openai/chat_model"
require "./langchain/providers/ollama/chat_model"
require "./langchain/providers/anthropic/chat_model"

module LangChain
end

# Alias pour la conformité avec le nom du shard (`langchain`).
alias Langchain = LangChain
