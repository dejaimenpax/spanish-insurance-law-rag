# Spanish Insurance Law RAG

[![CI](https://github.com/dejaimenpax/spanish-insurance-law-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/dejaimenpax/spanish-insurance-law-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Question answering over Spanish insurance and pensions legislation. Every answer cites the law,
article and paragraph it relies on, links to the official BOE text and states the consolidation
date of the version used. When the indexed law does not cover the question, the assistant says so
instead of guessing.

**Not legal advice.** Answers are generated automatically and may be incomplete or wrong. Always
check the official source.

## Why this is harder than a generic RAG

Legal text breaks the usual "chunk, embed, retrieve" recipe in a few specific ways, and most of
this repository exists to handle them:

1. **People cite provisions by number.** "¿Qué dice el artículo 23 de la Ley 50/1980?" is a lookup,
   not a semantic search, and "23" appears in hundreds of cross-references. Dense retrieval alone
   gets these right 7% of the time at rank 1.
2. **Structure carries meaning.** An apartado is only interpretable inside its article, its chapter
   and its norm, and some provisions are repealed or only apply to a subset of activities.
3. **The law changes.** The BOE republishes consolidated texts; the index has to follow those
   changes without a full rebuild.
4. **Wrong answers are expensive.** The system must abstain on out-of-scope questions and every
   claim must be traceable to a provision.

## Results

Retrieval evaluated on 157 answerable questions (provision-level match, see [eval/](eval/README.md)):

| Configuration | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| Dense (bge-m3) | 0.621 | 0.838 | 0.755 |
| BM25 (sparse) | 0.462 | 0.701 | 0.589 |
| Hybrid (RRF) | 0.627 | 0.873 | 0.762 |
| Hybrid + literal reference lookup | 0.697 | 0.943 | 0.831 |
| **Hybrid + references + cross-encoder rerank** | **0.799** | **0.968** | **0.910** |

Literal citations go from MRR 0.25 to 1.00 with the reference parser. Reranking only the top 10
candidates performs the same as 20 or 50, so the smallest pool was kept (about 0.7 s per query on
Apple MPS, 2.5 s on CPU). The full reasoning is in
[ADR 0003](docs/decisions/0003-retrieval.md).

## Architecture

```
BOE open-data API
      │  consolidated XML (+ index fingerprints)
      ▼
Ingestion ── parse hierarchy ── build provisions ── chunk by article / apartado
      │        (book › title › chapter › article › apartado, repeal status, scope)
      ▼
Qdrant ── dense vectors (bge-m3) + sparse BM25 (Spanish stemmer, keeps "20/2015", "bis")
      │
      ▼
Retrieval ── literal reference parser ──┐
          └─ hybrid search (RRF) ───────┴─▶ cross-encoder rerank (bge-reranker-v2-m3)
      │
      ▼
Answer service ── abstain below score threshold (no LLM call)
               └─ Claude with native search-result citations, streamed over SSE
      │
      ▼
FastAPI (/ask, /ask/stream, /norms, /health, /ready) + static UI with norm filters
```

Design decisions are recorded as ADRs: [corpus scope](docs/decisions/0001-corpus-scope.md),
[chunking and tables](docs/decisions/0002-chunking-and-tables.md),
[retrieval](docs/decisions/0003-retrieval.md).

## Corpus (phase 1)

Ten norms from the BOE consolidated-legislation API, among them Ley 50/1980 de Contrato de Seguro,
Ley 20/2015 (LOSSEAR) and its regulation, the distribution rules of RDL 3/2020 (book two, title I),
pension plans and funds law and its regulation, compulsory motor liability insurance and the
Consorcio de Compensación de Seguros (extraordinary risks). Legal texts are not
redistributed here; they are downloaded from the official source at ingestion time. Ingestion is
incremental: BOE index fingerprints and per-block hashes mean only changed provisions are
re-embedded.

## Run it

```bash
cp .env.example .env          # add ANTHROPIC_API_KEY
docker compose up             # Qdrant, then ingestion, then API + UI on http://localhost:8000
```

The first run downloads the texts and models and embeds about 2,500 chunks on CPU. Later runs only
re-index what the BOE changed.

CLI:

```bash
uv run insurance-rag ingest --dry-run      # parse and print statistics without indexing
uv run insurance-rag search "plazo para comunicar el siniestro"
uv run insurance-rag eval retrieval --configs dense,hybrid,hybrid+refs+rerank
```

## Engineering

Python 3.12, uv, FastAPI, Qdrant, sentence-transformers, Anthropic SDK. Typed throughout (mypy),
linted with ruff, 85 unit tests with fake retriever and model, and integration tests against a
real Qdrant service container in GitHub Actions. Structured logging includes per-request token
usage and cost.

```bash
uv sync
uv run pre-commit install
uv run pytest                    # unit
uv run pytest -m integration     # needs Qdrant on :6333
```

## Limitations and next steps

The evaluation set was drafted with an LLM from sampled provisions and checked against the gold
text for doubtful cases, but has not had a full legal review (it is marked `draft`). Only
retrieval is measured so far; the next step is an answer-level evaluation (citation correctness,
faithfulness and abstention precision on the 20 out-of-scope questions). Phase 2 adds EU
regulation (Solvency II delegated acts, IDD).

## License

Code: [MIT](LICENSE).
