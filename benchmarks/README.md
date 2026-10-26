# Benchmarks — `langchain.cr`

Ce document présente les mesures de performance chiffrées de `langchain.cr` compilé sous Crystal en mode `--release`.

## Résumé Exécutif

- **Overhead LCEL (`|`)** : **~1.02×** par rapport aux appels manuels directs (4,45 millions d'invocations/seconde). L'abstraction `Runnable` ne coûte quasiment rien à l'exécution.
- **Débit de batch concurrent** : **~198 000 messages/seconde** (pour un modèle in-memory avec concurrence bornée à 5 via canaux CSP).
- **Similarité cosinus vectorielle** : **~944 millions de calculs/seconde** sur des vecteurs de dimension 1536 (temps unitaire : **1,06 ns**).
- **Découpage récursif de texte** : **~71 000 documents/seconde** sur des blocs de 5,5 Ko (14 µs par document).

---

## Résultats Détaillés

### 1. Overhead LCEL vs Appels Directs

Comparaison entre l'exécution manuelle `prompt.invoke | model.invoke | parser.invoke` et la composition fluide `(prompt | model | parser).invoke` :

```
Appel direct (manuel) : 4.53M ops/s (220.96 ns)
Chaîne LCEL (pipe)    : 4.45M ops/s (224.92 ns) — overhead de 1.02× (4 ns)
```

### 2. Débit de Batch Concurrente (`batch`)

Exécution d'un lot de 50 requêtes avec canal de jetons (`max_concurrency: 5`) et collecte ordonnée dans un `Channel` :

```
50 requêtes traitées en 0.25 ms (~198 000 msg/s à concurrence 5)
```

### 3. Similarité Cosinus Vectorielle (`MathUtils.cosine_similarity`)

Calcul sur des vecteurs de dimension standard OpenAI (1536 dimensions) :

```
Cosine Sim (1536 dim) : 944.66M ops/s (1.06 ns, 0.0 B alloués par opération)
```

### 4. Découpage Récursif de Texte (`RecursiveCharacterTextSplitter`)

Découpage récursif hiérarchique avec séparateurs `["\n\n", "\n", " ", ""]`, `chunk_size: 200`, `chunk_overlap: 40` :

```
Recursive Splitter (~5.5 KB) : 71.45k ops/s (14.00 µs par passe)
```

---

## Reproduction des Mesures

Pour ré-exécuter la suite complète de benchmarks sur votre machine :

```bash
crystal run --release benchmarks/run_benchmarks.cr
```
