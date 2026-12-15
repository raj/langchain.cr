# Benchmarks — `langchain.cr`

This document presents the measured performance figures for `langchain.cr` compiled with Crystal in `--release` mode.

## Executive Summary

- **LCEL (`|`) overhead**: **~1.02×** compared to direct manual calls (4.45 million invocations/second). The `Runnable` abstraction costs almost nothing at runtime.
- **Concurrent batch throughput**: **~198,000 messages/second** (for an in-memory model with concurrency bounded to 5 via CSP channels).
- **Vector cosine similarity**: **~944 million computations/second** on 1536-dimension vectors (unit time: **1.06 ns**).
- **Recursive text splitting**: **~71,000 documents/second** on 5.5 KB blocks (14 µs per document).

---

## Detailed Results

### 1. LCEL Overhead vs Direct Calls

Comparison between manual execution of `prompt.invoke | model.invoke | parser.invoke` and the fluid composition `(prompt | model | parser).invoke`:

```
Direct call (manual): 4.53M ops/s (220.96 ns)
LCEL chain (pipe)    : 4.45M ops/s (224.92 ns) — 1.02× overhead (4 ns)
```

### 2. Concurrent Batch Throughput (`batch`)

Execution of a batch of 50 requests with a token channel (`max_concurrency: 5`) and ordered collection into a `Channel`:

```
50 requests processed in 0.25 ms (~198,000 msg/s at concurrency 5)
```

### 3. Vector Cosine Similarity (`MathUtils.cosine_similarity`)

Computation over standard OpenAI dimension vectors (1536 dimensions):

```
Cosine Sim (1536 dim) : 944.66M ops/s (1.06 ns, 0.0 B allocated per operation)
```

### 4. Recursive Text Splitting (`RecursiveCharacterTextSplitter`)

Hierarchical recursive splitting with separators `["\n\n", "\n", " ", ""]`, `chunk_size: 200`, `chunk_overlap: 40`:

```
Recursive Splitter (~5.5 KB) : 71.45k ops/s (14.00 µs per pass)
```

---

## Reproducing the Measurements

To re-run the full benchmark suite on your machine:

```bash
crystal run --release benchmarks/run_benchmarks.cr
```
