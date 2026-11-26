# Tutoriel 1 — Dialogue simple avec un modèle de chat

> **Objectif** : envoyer une conversation à un LLM et récupérer sa réponse.
> **Fichier de référence** : [`examples/01_simple_chat.cr`](examples/01_simple_chat.cr)
> **Prérequis** : Crystal ≥ 1.18. Une clé `OPENAI_API_KEY` pour l'exécution réseau (sinon le mode démo s'affiche).

```bash
export OPENAI_API_KEY=sk-...
crystal run examples/01_simple_chat.cr
```

---

## 1. Le concept central : les messages

Tout dialogue avec un LLM est une liste de messages typés, un par rôle :

| Type Crystal | Rôle sérialisé | Usage |
|---|---|---|
| `Core::SystemMessage` | `system` | instructions générales, garde-fous |
| `Core::HumanMessage` | `user` | ce que dit l'utilisateur |
| `Core::AIMessage` | `assistant` | les réponses du modèle |
| `Core::ToolMessage` | `tool` | résultats d'outils (tutoriel 5) |

Ces quatre structs héritent du type abstrait `Core::Message`.

## 2. Le code, pas à pas

### Instancier un modèle

```crystal
model = LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini", api_key: api_key)
```

`OpenAIChatModel` est un `OpenAICompatibleChatModel` préconfiguré pour
`https://api.openai.com/v1`. Sous le capot : un pool de connexions keep-alive,
des retries automatiques sur les erreurs 408/429/5xx/529 (`max_retries: 3` = jusqu'à
3 nouvelles tentatives, soit 4 requêtes ; `Retry-After` respecté mais
plafonné à 30 s) et des erreurs typées.

`temperature`, `max_tokens`, `top_p` et `stop` ne sont envoyés que si vous
les définissez — sinon le défaut du fournisseur s'applique (les modèles de
raisonnement o-series / gpt-5 refusent une température imposée).
`OpenAIChatModel` transmet `max_tokens` sous la clé `max_completion_tokens`
attendue par OpenAI ; les endpoints compatibles (Ollama, vLLM, Groq...)
gardent `max_tokens`.

### Construire la conversation

```crystal
messages = [
  LangChain::Core::SystemMessage.new("Tu es un assistant concis et précis."),
  LangChain::Core::HumanMessage.new("Explique la philosophie du langage Crystal en 2 phrases."),
] of LangChain::Core::Message
```

⚠️ **Piège de typage** : un littéral de tableau est typé avec ses éléments
concrets (`Array(SystemMessage) | Array(HumanMessage)` ici). Or les générics
Crystal sont **invariants** — il faut annoter `of LangChain::Core::Message`
pour obtenir un `Array(Message)`.

### Invoquer et lire la réponse

```crystal
response = model.invoke(messages)
puts response.content

if usage = response.usage
  puts "Total : #{usage.total_tokens} tokens"
end
```

`invoke` retourne un `Core::AIMessage` qui porte :
- `content` — le texte de la réponse ;
- `tool_calls` — les appels d'outils demandés (vide ici, voir tutoriel 5) ;
- `usage` — la consommation de tokens rapportée par le fournisseur
  (`prompt_tokens`, `completion_tokens`, `total_tokens`).

## 3. Sortie attendue

```
== Invocations directes avec gpt-4o-mini ==

Réponse du modèle :
Crystal cherche à offrir la lisibilité de Ruby avec la performance d'un langage
compilé : une syntaxe familière, un typage statique vérifié à la compilation.

Usage des tokens :
  Prompt     : 31
  Complétion : 28
  Total      : 59
```

## 4. Pour aller plus loin

- **Autres fournisseurs** : `OpenAICompatibleChatModel.new(model, base_url: "https://openrouter.ai/api/v1")` pour OpenRouter/DeepSeek/Groq/vLLM ; `AnthropicChatModel` pour l'API Messages ; `OllamaChatModel` en local (tutoriel 6).
- **Sans clé en attendant** : le mode démo du fichier exemple affiche la configuration sans appeler le réseau.
- **Erreurs** : `Errors::AuthenticationError` (401), `Errors::RateLimitError` (429 après retries), `Errors::APIError` (autres statuts) — toutes héritent de `Errors::Error`.

**Suivant** : [Tutoriel 2 — le streaming](tutorial_02_fr.md)
