# Tutoriel 2 — Streaming de tokens en temps réel

> **Objectif** : afficher les tokens au fil de leur génération, de deux manières.
> **Fichier de référence** : [`examples/02_streaming_chat.cr`](examples/02_streaming_chat.cr)
> **Prérequis** : Tutoriel 1. Clé `OPENAI_API_KEY` pour l'exécution réseau.

```bash
export OPENAI_API_KEY=sk-...
crystal run examples/02_streaming_chat.cr
```

---

## 1. Pourquoi deux modes de streaming ?

`langchain.cr` propose deux consommations du même flux SSE :

1. **Par bloc** (`stream`) — synchrone en apparence, idéal en CLI : on reçoit
   chaque fragment dans un bloc et la méthode retourne la réponse complète
   reconstituée à la fin.
2. **Par canal CSP** (`stream_channel`) — un producteur dans une fiber, le
   consommateur quand il veut : indispensable pour une interface web ou pour
   multiplexer plusieurs flux.

Les deux ne bloquent jamais le thread principal : les E/S réseau tournent sur
l'event loop des fibers Crystal.

## 2. Mode 1 — streaming par bloc

```crystal
full_response = model.stream(messages) do |chunk|
  print chunk.content
  STDOUT.flush
end
```

- chaque `chunk` est un `Core::AIMessageChunk` ; `chunk.content` est le
  fragment de texte du tour ;
- si le modèle appelle des outils en streamant, les fragments correspondants
  arrivent dans `chunk.tool_call_chunks` et sont **fusionnés par index** :
  l'`AIMessage` retourné porte des `tool_calls` complets et exploitables ;
- la valeur de retour est l'`AIMessage` intégral (contenu + tool_calls +
  `usage` — demandé via `stream_options.include_usage` côté OpenAI,
  désactivable avec `stream_usage: false`) ;
- `model.stream(messages, config)` applique `config.timeout` entre deux
  lectures du flux ; une erreur signalée en cours de flux (p.ex.
  `overloaded_error` Anthropic) lève l'erreur typée au lieu de livrer une
  réponse tronquée.

## 3. Mode 2 — streaming par canal

```crystal
channel = model.stream_channel(messages)
while chunk = channel.receive?
  print chunk.content
  STDOUT.flush
end
```

`receive?` retourne `nil` quand le canal est **fermé** — c'est le signal de fin
de flux normale. Si le flux échoue (clé invalide, coupure réseau...), les
fragments déjà émis sont livrés, puis `receive?` **relance l'exception
d'origine** (p.ex. `Errors::AuthenticationError`) : un échec n'est jamais
confondu avec une fin normale, et la fiber productrice ne crashe pas le
process. Même garantie pour `(prompt | model | parser).stream`.

## 4. Sortie attendue

```
== 1. Streaming via bloc (itérateur temps réel) ==
Au bord d'un récif vivait un crabe fier, qui trouva un jour une perse... 
Réponse complète reconstituée (312 octets).

== 2. Streaming via Channel Crystal (CSP producteur / consommateur) ==
...
Canal clos.
```

## 5. Sous le capot

- Le provider ouvre une requête `POST /chat/completions` avec `"stream": true`
  et parse le flux `text/event-stream` ligne à ligne (`SSEReader`).
- Les fragments d'appels d'outils arrivent découpés (l'`id` et le `name` sur le
  premier fragment, les arguments concaténés fragment par fragment) —
  `OpenAICompatibleChatModel#stream` les réassemble avant de construire
  l'`AIMessage` final.
- Côté Anthropic, `AnthropicChatModel#stream` traduit les deltas
  `text_delta` / `input_json_delta` avec la même interface : **le code
  consommateur ne change pas d'un octet** entre fournisseurs.

## 6. Streamer une CHAÎNE LCEL composée

Le streaming traverse aussi les chaînes `prompt | model | parser` —
`chain.stream` livre les tokens parsés au fil de l'eau :

```crystal
chain = prompt | model | LangChain::Core::StringOutputParser.new
chain.stream({"ville" => "Paris"}) { |token| print token }
```

Comment ça marche :

- **fast-path delta** : le modèle produit un flux de fragments
  (`chunk_producer?`), le parser le consomme (`chunk_consumer?`) — un canal
  Crystal relie les deux, chaque delta du modèle devient une `String` chez
  le consommateur ;
- les étapes sans sémantique delta (prompt, lambda...) se **dégradent
  proprement** (une émission unique) — `chain.stream` fonctionne sur TOUTE
  composition, sans jamais échouer ;
- les parsers JSON agrègent puis émettent le résultat final UNE fois (un
  JSON partiel ne se parse pas) ; `StringOutputParser`, lui, émet chaque
  morceau dès sa réception.

## 7. Pour aller plus loin

- Agréger des chunks à la main : `chunk1 + chunk2` (l'opérateur `+` de
  `AIMessageChunk` concatène contenu et fragments d'outils).
- Combiner avec le tutoriel 5 : un agent qui streame sa boucle ReAct
  (`agent.run_stream`, cf. tutoriel 5 §7).

**Précédent** : [Tutoriel 1](tutorial_01_fr.md) · **Suivant** : [Tutoriel 3 — LCEL](tutorial_03_fr.md)
