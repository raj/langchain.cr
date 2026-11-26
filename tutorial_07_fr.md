# Tutoriel 7 — Pipeline RAG complet (in-memory)

> **Objectif** : faire répondre le modèle sur **vos** documents.
> **Fichier de référence** : [`examples/07_rag_in_memory.cr`](examples/07_rag_in_memory.cr)
> **Prérequis** : Tutoriels 3 et 6. **L'exemple tourne hors ligne** (embeddings factices inclus).

```bash
crystal run examples/07_rag_in_memory.cr
```

---

## 1. Les cinq étapes du RAG

```
Document brut
   │ ① TextSplitter        découpe en morceaux de taille bornée
   ▼
Array(Core::Document)
   │ ② Embeddings          texte → vecteur
   ▼
③ InMemoryVectorStore      indexation (similarité cosinus)
   │ ④ VectorRetriever     requête → top-K documents
   ▼
⑤ Chaîne LCEL              contexte injecté dans le prompt du modèle
```

## 2. Découpage du corpus

```crystal
splitter = LangChain::RAG::RecursiveCharacterTextSplitter.new(
  chunk_size: 120,     # taille max d'un morceau (caractères)
  chunk_overlap: 20    # chevauchement entre morceaux consécutifs
)
chunks = splitter.split_text(document_text)
docs = chunks.map { |content| LangChain::Core::Document.new(content) }
```

Le découpeur récursif essaie les séparateurs dans l'ordre
`["\n\n", "\n", " ", ""]` : il préfère couper entre paragraphes, puis entre
lignes, puis entre mots — et ne casse un mot qu'en dernier recours. Les
métadonnées sont conservées par morceau via `split_documents`.

Les séparateurs sont **conservés** en tête du morceau qui les suit
(`keep_separator: true` par défaut, comme LangChain.py) : un chunk qui
commence à un titre Markdown garde son `# `. Un document identifié
(`Document#id`) donne des chunks d'id uniques `"<id>:<rang>"`.

Variantes : `CharacterTextSplitter` (un séparateur unique, défaut `"\n\n"`,
séparateur supprimé par défaut) et `MarkdownTextSplitter` (préserve titres
et blocs de code).

## 3. Indexation

```crystal
store = LangChain::RAG::InMemoryVectorStore.from_documents(docs, embeddings)
```

Tout modèle d'embeddings implémente `RAG::BaseEmbeddings` —
`OllamaEmbeddings` en local, `OpenAICompatibleEmbeddings` en distant, ou un
modèle maison pour les tests. Les fournisseurs intégrés découpent les grandes
listes en lots (`batch_size:`, 128 par défaut), acceptent `max_retries:`, et
lèvent `Errors::MalformedResponseError` sur une réponse inattendue (proxy,
nombre de vecteurs incohérent) :

```crystal
class SimpleEmbeddings < LangChain::RAG::BaseEmbeddings
  def embed_documents(texts : Array(String)) : Array(Array(Float64))
    texts.map { |t| embed_query(t) }
  end

  def embed_query(text : String) : Array(Float64)
    [text.size.to_f64,
     text.downcase.count("crystal").to_f64 * 10.0,
     text.downcase.count("compilateur").to_f64 * 10.0]
  end
end
```

## 4. Recherche sémantique

```crystal
retriever = store.as_retriever(k: 2)
resultats = retriever.invoke("syntaxe de Crystal et compilateur")
resultats.each { |doc| puts doc.page_content }
```

`VectorRetriever` est un `Runnable(String, Array(Document))` : il se pipe
directement en tête de chaîne LCEL.

### Filtrer par métadonnées

En RAG multi-sources, restreignez la recherche AVANT la similarité — un
filtre d'égalité (sémantique ET, valeurs `JSON::Any`) :

```crystal
retriever = store.as_retriever(k: 2, filter: {
  "source" => JSON::Any.new("doc_b"),
})
```

Seuls les documents dont les métadonnés contiennent **toutes** les paires
du filtre sont candidats ; le top-k est sélectionné parmi eux, et si rien
ne correspond, la recherche retourne `[]` **sans même vectoriser la
requête** (aucun appel d'embedding facturé).

## 5. La chaîne RAG complète

Le retriever fournit le contexte, le prompt l'injecte, la chaîne LCEL
(tutoriel 3) conclut :

```crystal
question = "Quels sont les atouts de Crystal ?"

docs = retriever.invoke(question)
prompt = LangChain::Core::PromptTemplate.from_template(
  "Réponds en t'appuyant uniquement sur ce contexte :\n{contexte}\n\nQuestion : {question}"
)

reponse = (prompt | model | LangChain::Core::StringOutputParser.new).invoke({
  "contexte" => docs.map(&.page_content).join("\n---\n"),
  "question" => question,
})
puts reponse
```

Pour un assemblage 100 % pipe, `LambdaRunnable` fait la jointure
retriever → prompt :

```crystal
format_docs = LangChain::Core::LambdaRunnable(
  Array(LangChain::Core::Document), Hash(String, String)
).new do |docs|
  {"contexte" => docs.map(&.page_content).join("\n---\n")}
end
```

À combiner avec `ChatPromptTemplate` pour injecter également la question en
dur dans la chaîne.

## 6. Sortie attendue (hors ligne)

```
== 1. Découpage du texte source ==
3 morceaux créés avec chunk_size=120 et chunk_overlap=20.

== 2. Indexation dans le VectorStore in-memory ==
3 entrées indexées.

== 3. Recherche sémantique via le Retriever LCEL ==
[Extrait 1]
Crystal est un langage de programmation à usage général...
```

## 7. Pour aller plus loin

- **`InMemoryVectorStore`** : par recherche cosinus exacte — parfait jusqu'à
  quelques dizaines de milliers de vecteurs ; index persistants (SQLite, pgvector)
  en perspective pour les gros corpus.
- **Métadonnées** : `Document.new(content, {"source" => ...})` puis filtre
  à l'ingestion via `as_retriever(filter:)` — le pré-filtrage précède
  l'embedding (cf. §4).
- **`add_texts`** / `store.clear` : indexation incrémentale.

**Précédent** : [Tutoriel 6](tutorial_06_fr.md) · **Suivant** : [Tutoriel 8 — MCP](tutorial_08_fr.md)
