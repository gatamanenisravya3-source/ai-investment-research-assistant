# Local-model answer review — October 6, 2026

Qwen 2.5 3B with Nomic embeddings, local Ollama, CPU inference with four chat threads.
Six fictional documents were split into 20 chunks and embedded in a separate PostgreSQL
database. See `ollama-models.txt` for model IDs and the runtime image digest.

Actual HTTP responses: `ollama-evaluation.json`. Review below compares each answer with
the source TXT and the reference answer. This review was performed by the coding
assistant, not an independent human evaluator. No Ragas or production-quality score
is claimed. The corpus and questions are small, synthetic, and not held out.

| Question | Requested facts in generated answer | Source retrieved and cited | Seconds | Model self-check |
|---|---|---|---:|---|
| Solara FY2025 margin | 27.4%, prior 24.1%; polysilicon costs, yields, tariff offset | Yes | 39.04 | Accepted |
| Northbridge OS growth | 58% | Yes | 25.63 | Accepted |
| Solara Q2 FY2026 guidance | $1.65–$1.70 billion | Yes | 34.65 | Rejected after retry |
| Northbridge customer concentration | Approximately 31% | Yes | 29.72 | Accepted |
| Solara capital allocation | $150 million repurchase; battery and Reno investment | Yes | 36.07 | Accepted |
| Northbridge Q2 FY2026 guidance | $860–$890 million | Yes | 131.01 | Accepted |

All six answers include the facts directly requested and a correct source filename.
The short growth and guidance answers omit supplemental prior-year/prior-guidance
figures included in the reference answers. They are not complete reproductions of the
reference answers. Median observed request duration was 35.36 seconds; range
25.63–131.01 seconds. These are single-run laptop timings with other containers running.

## Failures found and addressed

1. The initial eight-thread run was very slow. Four chat threads substantially improved
   the short diagnostic and first end-to-end request, though latency remains variable.
2. The initial margin answer omitted inline citations yet passed the old checker.
   Real-model citation validation now requires at least one valid source name, and the
   generation prompt specifies exact filenames. Initial evidence is retained in
   `ollama-initial-diagnostic.json`.
3. A semantic-check failure previously fell back to a positive structural verdict.
   It now leaves the answer unverified; a regression test covers this.
4. With no evidence for year 2099, the model abstained but fabricated a PDF filename.
   `ollama-before-abstention-fix.json` preserves that failure. Empty retrieval now returns
   a deterministic abstention without calling the generator. Final HTTP verification
   is saved in `ollama-final-check.json`.

## Remaining limitations

- The same small model both generates and critiques. It rejected the correctly sourced
  Solara guidance answer. Groundedness is a fallible self-check, not an accuracy score.
- Valid source names alone do not prove every claim is supported. Citation formatting
  is paragraph-level in some answers rather than one citation per sentence.
- The synthetic Solara 10-K itself says 240 basis points despite margins moving from
  24.1% to 27.4% (330 basis points). This run did not repeat the erroneous delta. Source
  reconciliation and arithmetic checks remain useful future work.
- Timing fields inside retry traces reflect the latest stage attempt; use the externally
  measured elapsed seconds for full-request latency.
- Final rebuilt-container checks passed: local readiness, 20 stored chunks, repeat
  ingestion skipping all 20 chunks, and deterministic no-evidence abstention. A fresh
  browser submission of the margin question returned the correct cited answer in
  8.85 seconds with warm models; screenshot: `ollama-ui.png`. This separate warm run
  is not included in the six-question latency summary.
- Evaluation should be expanded with independently reviewed questions, numerical
  checks, conflicting periods, misleading sources, and a held-out test set before
  broader performance claims.
