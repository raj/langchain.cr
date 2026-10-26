# Tutoriel 6 — Modèles 100 % locaux avec Ollama

> **Objectif** : exécuter chat et embeddings sans clé d'API, sur son poste.
> **Fichier de référence** : [`examples/06_local_ollama.cr`](examples/06_local_ollama.cr)
> **Prérequis** : [Ollama](https://ollama.com) installé et lancé.

```bash
ollama pull llama3.1            # modèle de chat (~4,7 Go)
ollama pull nomic-embed-text    # modèle d'embeddings (~274 Mo)
crystal run examples/06_local_ollama.cr
```

---

## 1. Aucune clé, aucune facturation

```crystal
model = LangChain::Providers::OllamaChatModel.new("llama3.1")
```

Par défaut, `OllamaChatModel` cible `http://localhost:11434/v1` — l'endpoint
**compatible OpenAI** du serveur Ollama. Concrètement :

- même transport que les fournisseurs distants (pool keep-alive, retries,
  streaming) ;
- un jeton factice `Bearer ollama` — Ollama n'exige rien ;
- **tout le reste du code est inchangé** : les tutoriels 1 à 5 fonctionnent à
  l'identique en local.

## 2. Chat local dans une chaîne LCEL

```crystal
prompt = LangChain::Core::PromptTemplate.from_template(
  "Donne 3 bonnes raisons d'apprendre {sujet} :"
)
chain = prompt | model | LangChain::Core::StringOutputParser.new

puts chain.invoke({"sujet" => "le langage Crystal"})
```

## 3. Embeddings locaux

```crystal
embeddings = LangChain::Providers::OllamaEmbeddings.new("nomic-embed-text")
vecteur = embeddings.embed_query("la concurrence par fibers")
# => [0.013, -0.27, 0.11, ...]  (768 dimensions pour nomic-embed-text)
```

- `embed_query(text)` — pour la requête de recherche ;
- `embed_documents(texts)` — pour indexer un corpus (envoi en lot) ;
- `dimensions:` optionnel pour tronquer (`nomic-embed-text` supporte la
  réduction dimensionnelle) ;
- à combiner avec le vector store du [tutoriel 7](tutorial_07_fr.md).

Si votre poste expose Ollama ailleurs : `OllamaChatModel.new("llama3.1",
base_url: "http://192.168.1.10:11434/v1")`.

## 4. Quand choisir Ollama ?

| Critère | Ollama local | API distante |
|---|---|---|
| Confidentialité des données | ✔ rien ne sort du poste | ✖ |
| Coût | gratuit | au token |
| Latence réseau | nulle | variable |
| Qualité des modèles | limitée à la RAM/GPU | frontier |
| Appels d'outils (tool calling) | modèles récents ✔ | ✔ |

Le même code permettant les deux, on peut développer/tester en local puis
basculer en production en changeant **une ligne** :

```crystal
model = LangChain::Providers::OllamaChatModel.new("llama3.1")
# …devient en production :
model = LangChain::Providers::OpenAIChatModel.new("gpt-4o-mini", api_key: ENV["OPENAI_API_KEY"])
```

**Précédent** : [Tutoriel 5](tutorial_05_fr.md) · **Suivant** : [Tutoriel 7 — RAG](tutorial_07_fr.md)
