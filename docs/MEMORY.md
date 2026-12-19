# Causal memory

## 1. Model

A **relic** is a memory with provenance. It is not a string in a vector index.

| Field | Meaning |
| --- | --- |
| `id` | stable id |
| `kind` | `fact`, `event`, `preference`, `promise`, `relationship` |
| `text` | the memory, in natural language |
| `importance` | 0..1, used in retrieval and decay |
| `confidence` | 0..1, extraction confidence |
| `created_at` | when it happened |
| `last_accessed_at` | last retrieval |
| `last_decayed_at` | last decay application |
| `branch_id` | the timeline it belongs to |
| `source_turn` | the turn that produced it |
| `source_id` | the message id, for provenance |
| `status` | `active`, `superseded`, `tombstoned`, `quarantined` |
| `keywords` | token cache |
| `parent_id` | fork lineage |
| `meta` | tombstone reason, corrections, tags |

## 2. Retrieval

```text
score = 0.60 * relevance
      + 0.25 * importance
      + 0.15 * recency
```

- **relevance**: Jaccard over lightly stemmed tokens (character bigrams for
  CJK).
- **importance**: the stored weight.
- **recency**: `0.5 ** (age / half_life)`, default half-life 7 days.
- **trust factor**: the total is multiplied by the relic's provenance tier
  relative to the extractor baseline — `min(1, TRUST_SCORES[tier] / 0.8)`, so
  `extracted`, `user_confirmed` and `user_authored` are `1.0`, `imported` is
  `0.625` and `external` is `0.375`. A relic whose tier is `imported` or
  `external` is written `quarantined` and only reaches retrieval after an
  explicit `release()`; releasing it keeps the tier, so the weight still
  applies.

When a query embedding and per-relic embeddings are available, relevance
becomes a hybrid:

```text
relevance = 0.5 * jaccard + 0.5 * cosine(query_embedding, relic_embedding)
```

Vectors live in the `memory_embeddings` table (SQLite schema v25; the Postgres
adapter keeps its own migration list) and never appear in API payloads. The default provider is a deterministic signed-hash projection of
the token stream (offline, zero dependencies); setting
`LARES_EMBEDDING_BASE_URL/_API_KEY/_MODEL` switches to any OpenAI-compatible
`POST /embeddings` endpoint. Missing vectors, provider errors, and dimension
mismatches fall back to the keyword score, so retrieval degrades instead of
failing.

A stored vector carries its identity, keyed since v25 by
`(tenant_id, memory_id, model)`: one relic holds one vector per model.
Provider identity names the space: the deterministic embedder is
`deterministic-hash-<dim>` (default `deterministic-hash-256`) and the
OpenAI-compatible embedder is `openai-compatible-embeddings:<model>`, so a
dimension or model change writes a new row instead of comparing or
overwriting another space.
`save_embedding` compares the offered dimension with the same tenant and model's
rows and refuses a disagreement with `EmbeddingDimensionMismatch`; a vector
whose relic is gone keeps the `''` tenant sentinel so a scan never attributes
it. `get_embeddings(..., model=...)` and `exact_embedding_scan` read one model, and
the service readers pass the active provider's model, so two spaces are never
compared.

`exact_embedding_scan(tenant_id, vector, k, model=...)` is the reference
reader for one tenant and model's JSON vectors ranked by cosine, descending,
tie-broken by memory id. The production upgrade path is a pgvector column behind the same repository
port; the Postgres adapter probes for the `vector` extension once at startup,
reports the mode through `embedding_index_mode()` (`json` or `pgvector`), and
orders by `<=>` when it is installed. Without the extension it keeps the JSON
path and never raises.

A model swap never silently mixes spaces. Retrieval, topic matching and fork
copy read `get_embeddings(..., model=<active provider>)`, and the maintenance
backfill treats a relic as missing when it has no row for the active model.
`lares db reindex` runs that rebuild explicitly in bounded batches and keeps
the previous model's rows, so a rollback is immediate. `lares embeddings
cutover` is the read-only gate before the env flip: a tenant is ready only
with coverage `1.0` and recall at or above the target (see OPERATIONS).

On a pgvector server `lares db reindex --index` adds an HNSW (or IVFFlat)
partial index per embedding dimension; the reader casts the stored JSON to the
same `vector(<dim>)`, so the planner can use it. SQLite and the in-memory store
stay exact and report `mode: json`.

`retrieve` also enforces `max_chars` and touches selected relics, so recency
reflects use.

### 2.1 Fusion (P15a-1)

The prompt path calls `rank_candidates(..., fusion=True)`, which fuses three
rankings over the same filtered pool by reciprocal-rank fusion
(`RRF_K = 60`, `FUSION_VERSION = "rrf-1"`):

| Signal | Value | Weight |
| --- | --- | --- |
| `lexical` | Okapi BM25 (`k1 = 1.2`, `b = 0.75`) | 1.0 |
| `dense` | cosine, when a query and relic vector exist | 1.0 |
| `quality` | importance + recency, times trust and scope, no term overlap | 0.3 |

BM25's document frequencies come from the pool the reader may see for this turn
— tenant, branch, scope and share filters already ran — so idf cannot count
another reader's relics. A term in no document scores zero, and a relic with no
lexical overlap gets no lexical rank. `quality` is weighted lower because the
legacy composite already folds relevance in through Jaccard.

Sorting falls through to `created_at` and then the memory id, so replicas over
the same pool agree byte for byte. Each citation carries a `fusion` object
(version, `k`, weights, BM25, fused score, every rank and contribution), `null`
on the legacy path. `score()` and `retrieve()` keep the legacy arithmetic: that
is what a replay of an older snapshot must reproduce.
`tests/test_memory_fusion.py` reports recall@1 and nDCG@3 for both paths.

### 2.2 Rerank (P15a-2)

`LARES_RERANK=lexical` adds a bounded second pass over the fused head. The
reranker sees only the top `RERANK_TOP_N = 20` candidates, so the work is
bounded by count as well as by `RERANK_TIMEOUT = 0.25s`. The shipped
`LexicalReranker` is a deterministic, zero-cost cross-encoder stand-in: query
term coverage, CJK bigram presence and an exact-phrase bonus. It is the local
baseline the port was built against, not a model call.

The contract is that a reranker can cost latency but never a result. A provider
error, a deadline overrun, a wrong-length score list or a non-finite score all
leave the fused order exactly as it was. Every candidate then carries a
`rerank` receipt:

`{"version": 1, "model": "lexical-overlap", "top_n": 20, "status": "reranked",
"score": 1.5, "rank": 1, "cost_micros": 0}`

`status` is `reranked`, `fallback` (with a `reason`), `outside_window` or
`empty`; `cost_micros` is the whole batch's cost, repeated per candidate so a
receipt is self-contained. Without `LARES_RERANK` the field is `null` and the
fusion order is untouched, so a replay of an older snapshot still reproduces;
an unknown value raises at startup instead of silently retrieving with the
default quality.

### 2.3 Diversity (P15a-3)

`LARES_MMR_LAMBDA` opts into greedy maximal marginal relevance over the fused
head (top 32). Relevance is the fused RRF score normalised to the head maximum;
redundancy is the highest similarity to anything already picked — cosine when
both relics have vectors, token Jaccard otherwise. Each pick maximises
`lambda * relevance - (1 - lambda) * redundancy`. `lambda=1` is pure relevance
and provably a no-op (the fused order survives); lower values trade relevance
for coverage. The MMR pass runs after rerank, so the two compose and `k` and the
`max_chars` budget still apply to the final order.

On the fixture in `tests/test_memory_mmr.py` (three paraphrases of the same
tram fact plus one gold relic), `lambda=0.7` moves the gold relic into the top
three: recall@3 rises `0.0 -> 1.0`, nDCG@3 `0.4307 -> 0.6309`, and mean top-3
token Jaccard falls `0.7000 -> 0.4611`. Every candidate carries an explainable
`mmr` receipt — `version`, `lambda`, `top_n`, `relevance`, `redundancy`,
`score`, `rank` — so a reviewer can see why a relic was or was not surfaced
without replaying the greedy loop. The field is `null` when the switch is unset;
an out-of-range or non-numeric value raises at startup.

## 3. Write pipeline

1. A turn settles.
2. An extractor proposes relics (kind, text, importance, confidence, source).
3. A deduper checks for contradictions and near-duplicates.
4. A writer appends the relic with `branch_id` and `source_turn`.
5. If it contradicts an existing active relic, the old one is **superseded**, not
   deleted.
6. The relationship and Canon are updated if relevant.

Extraction is asynchronous. The chat path only reads.

The reference kernel implements step 3 in `memory.plan_writes`:

- exact or near-duplicate (Jaccard >= 0.8 on tokens, same kind) is skipped and
  the existing relic's importance/confidence is refreshed;
- a preference flip (opposite polarity on the same object, e.g. `I prefer
  tea` → `I hate tea`, or `我喜欢` → `我不再喜欢`) supersedes the old relic with
  `supersede_reason: contradiction`;
- everything else is appended as a new active relic.

The same reconciliation runs inline (`extraction.status: applied`) or on the
background worker (`LARES_ASYNC_EXTRACTION=1`, `status: queued`).

### Model-backed extraction (#21 21c)

`HeuristicExtractor` is still what the service constructs. `ModelExtractor` is
the opt-in `Extractor` adapter that asks a supplied `complete(prompt) -> str`
callable for candidates, so the core keeps no provider dependency and a test can
script the reply — including a hostile one. The turn text reaches the model only
through `untrusted.extraction_payload`, which carries the rule and a per-call
nonce and escapes sentinel/instruction shapes; the reply is untrusted too, so it
is parsed strictly: a candidate survives only when its quote appears exactly
once in the turn text, and the evidence span is derived from that quote rather
than invented. Every candidate is declared `trust_tier="external"`, so
admission quarantines it and only `release()` makes it retrievable — a model
talked into "remembering" something cannot put that text into retrieval.

## 4. Decay and consolidation

- Decay reduces importance over time; it never deletes.
- Consolidation summarizes clusters of episodic relics into semantic relics.
- The source relics remain; the summary links back.
- The user can pin a relic to stop decay.

All four mechanics are implemented. The maintenance pass
(`lares maintain`, `POST /v1/maintenance/run`, or the recurring
`maintenance.tick` job on the durable queue):

- applies decay to every active relic; pinned relics (`meta.pinned`,
  set via `POST /v1/memories/:id/pin`) are skipped at the kernel level;
- clusters event relics that share at least a third of their tokens and are
  older than `LARES_CONSOLIDATION_MIN_AGE_DAYS` (default 14);
- writes one `Recap:` summary relic per cluster with
  `meta.consolidated_from`, links the sources with
  `meta.consolidated_into`, and never merges relics across branches —
  a summary is a fact about one timeline;
- backfills embeddings for relics written before a provider was configured
  (or whose vector is missing), in batches, without failing the pass;
- prunes events and finished jobs older than `LARES_RETENTION_DAYS`
  (default 90; `0` disables pruning) while keeping the `dsar.erased` audit
  event forever.

Tombstones are not hard deletes. Hard delete exists only for DSAR/erasure
(`POST /v1/dsar/:userId/erase`), which removes rows across every table —
including stored embeddings — and keeps only the `dsar.erased` audit event.

## 5. Branches

- Every conversation has a `branch_id`.
- `fork(memories, from, to, user_id=...)` copies one owner's active relics with
  copy-on-write and a `parent_id`; `main` is shared, so the owner filter is what
  keeps one person's text out of another person's child branch (ADR 0016).
- `rollback(memories, branch, to_turn, user_id=..., source_ids=...)` tombstones
  one owner's relics with `source_turn > to_turn`; when `source_ids` is given,
  only relics read from those messages move, so a rollback of one conversation
  does not reach the same person's other conversation.
- The original branch is never mutated by a rollback on a child.

This is a correctness requirement: regeneration and history edits are normal, and
"remembering a future that was rolled back" destroys trust.

## 6. Corrections

The user can edit or delete a relic. The product should:

- create a new relic with the corrected text;
- mark the old one `superseded`;
- keep a link and a reason;
- re-run retrieval on the next turn.

Tombstones are not hard deletes. Hard delete exists only for DSAR/erasure.

## 7. Evaluation

| Metric | Definition |
| --- | --- |
| recall@k | expected relic appears in top k |
| precision | injected relics that are relevant |
| contradiction rate | retrieved pairs that conflict |
| future-leak rate | relics from a rolled-back branch appearing after rollback |
| correction acceptance | user corrections that change the next reply |

CompanionBench v0 covers recall, CJK recall, branch isolation, persona, quiet
hours, and the safety gate deterministically. CompanionBench v1 adds
conversation-scale rates (contradiction, future leak, correction acceptance,
proactive simulation) plus a model-judge port; see
[docs/COMPANIONBENCH.md](COMPANIONBENCH.md).
