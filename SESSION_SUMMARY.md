# Session Summary — AI Investment Research Assistant

Internal reference documenting how this project was built, the architectural decisions
behind it, and the exact current state of the codebase. Written as a handoff/checkpoint
document, not user-facing documentation (see `README.md` for that) or a resume-accuracy
reference (see `PROJECT_NOTES.md` for that).

## What this project is

A multi-agent RAG system that answers investment research questions with source-backed
citations, retrieved from SEC-filing-style documents, earnings-call-style transcripts, and
shareholder-letter-style financial reports (all synthetic sample data, clearly labeled as
such). It runs entirely at zero cost — no OpenAI key, no Pinecone account, no AWS account —
with every paid/optional integration degrading gracefully when unconfigured.

## How the project evolved (chronological)

1. **Initial build** — scaffolded from the resume bullet describing this project. Built the
   core pipeline: LangGraph multi-agent flow (planner → research → analysis → critique),
   PGVector + optional Pinecone hybrid retrieval via reciprocal rank fusion, a mock-mode
   `LLMClient` abstraction so the whole thing runs with zero API keys, FastAPI backend,
   Streamlit UI, Docker Compose stack, GitHub Actions CI, and Ragas/TruLens/MLflow
   scaffolding. Verified end-to-end via live Docker containers, not just written and
   assumed to work.
2. **Iterative hardening** — added a third sample-document type (shareholder letters) to
   match the resume's "financial reports" claim, added test coverage for the eval harness
   and the Pinecone-enabled retrieval path, wired the eval harness into CI.
3. **First UI polish pass** — restyled the originally-plain Streamlit app with a light
   theme, gradient header, citation cards, a system-status sidebar, response timing, and a
   "Clear conversation" button. Caught and fixed a real bug during this pass: the clear
   button's `disabled` state was computed one Streamlit rerun behind reality.
4. **Production-grade upgrade** (the largest single phase — 14 sub-phases, all completed
   and verified) — see **Architecture** and **Key engineering decisions** below for what
   this added. Every phase was verified against the live running stack, not just written;
   several real bugs were caught this way (a Windows/OneDrive file-permission issue from
   adding non-root Docker users, a BM25 IDF-degenerates-at-tiny-corpus-size test bug, a
   stale-Streamlit-session display issue, an untested `TypedDict` dynamic-key mypy error).
5. **Portfolio website tangent (abandoned)** — the user asked for a separate multi-page
   personal portfolio website, then clarified it was meant for a different chat session.
   No files were created; this repo was never touched by that request.
6. **Second UI polish pass** — a full CSS re-theme to a dark navy/indigo palette with white
   glassmorphic content cards. Verified live (real computed styles, real interactions), and
   one real bug was caught and fixed (the Research Trace tabs' CSS selector targeted
   `button[role="tab"]`, but the live DOM actually uses `<div data-testid="stTab">`, so the
   rule silently matched nothing and left unselected tab text nearly invisible — white-ish
   text on a white card).
7. **Third UI redesign (in progress — see "Current in-flight work" below)** — the user
   rejected the second pass as looking like generic bright-white "Streamlit demo" cards
   with low contrast and awkward spacing, and asked for a fundamentally different, denser,
   fully-dark "Bloomberg/FactSet-style AI research terminal" layout instead of a re-skin.

## Architecture

```
Streamlit UI  --HTTP-->  FastAPI  -->  LangGraph pipeline
                                        Planner -> Research -> Analysis -> Critique
                                                     |
                                    +----------------+----------------+
                                    |                |                |
                                PGVector         Pinecone          BM25 keyword
                                (always on)      (optional)        index
                                    |                |                |
                                    +-------- Reciprocal Rank --------+
                                              Fusion + metadata
                                              filter + lexical rerank
```

- **LLM abstraction** (`src/llm/client.py`): one interface — `chat()`,
  `embeddings.embed_query()`, `embeddings.embed_documents()` — across three backends:
  deterministic mock (hashing-trick bag-of-words embeddings + template-based citation
  extraction, explicitly documented as *not* a real semantic model), local Ollama, or
  OpenAI. Mode resolves from `LLM_MODE` (explicit) or auto-detects from what's configured.
- **Retrieval** (`src/retrieval/`): PGVector (dense, always on), Pinecone (dense, optional,
  degrades gracefully if configured-but-erroring), BM25 (sparse keyword, rebuilt from the
  corpus per query — fine at this scale, a documented limitation at larger scale), fused via
  RRF, optionally metadata-filtered (company/fiscal-year, pushed down natively to the
  vector stores) and lexically reranked (a heuristic token-overlap re-score, explicitly
  *not* a trained cross-encoder).
- **Agents** (`src/agents/`): four LangGraph nodes, each independently testable, with a
  capped conditional retry from critique back to research.
- **Ingestion** (`src/ingestion/`): filename-derived metadata (company/document_type/
  fiscal_year/quarter — parsed, not fabricated), deterministic content-hash IDs, a
  manifest-based idempotency ledger (`data/.ingestion_manifest.json`, gitignored) plus
  vector-store-level upsert-by-ID as a correctness backstop.
- **Observability** (`src/observability/`): structured JSON logging (stdlib `logging`, no
  new dependency), per-request correlation IDs threaded through the whole LangGraph state,
  real per-stage latency timing — all surfaced via a `trace` object in the API response and
  the UI's research-trace panel.
- **API** (`src/api/`): FastAPI. `GET /health` is liveness-only (no dependency checks);
  `GET /ready` does a real Postgres connectivity probe plus Pinecone/MLflow/LLM-mode status
  and returns 503 if not ready — this split was a direct user correction (originally had it
  backwards). A global exception handler ensures raw tracebacks never reach the client.
- **Evaluation** (`src/eval/`): `retrieval_comparison.py` measures real hit-rate (against
  hand-labeled `expected_source` ground truth — not an LLM judgment) and real latency across
  PGVector-only / BM25-only / Hybrid RRF / Hybrid RRF+rerank, with no LLM judge needed —
  this replaced an earlier "proxy metrics" approach the user explicitly rejected as
  looking too much like real scores while not being real. `ragas_eval.py` runs actual Ragas
  scoring only when a judge model is configured, and otherwise prints no numbers at all,
  by design.

## Key engineering decisions (condensed — full rationale in `README.md`)

- **LangGraph** for genuine conditional control flow (the retry-on-ungrounded edge is real
  branching, not a linear chain).
- **RRF** to fuse dense + sparse retrieval without needing comparable score scales.
- **BM25 added** because the retrieval-comparison experiment shows it measurably
  outperforms PGVector alone on this corpus when using the mock (non-semantic) embedder —
  a genuinely data-backed reason, not decoration.
- **Manifest-based idempotency** instead of querying the vector store for existing IDs —
  simpler, more portable, backed up by upsert-by-ID at the store layer regardless.
- **Mock mode everywhere** so the entire system — ingestion through evaluation — is
  runnable and testable with zero external accounts, with every mock component explicitly
  labeled as a mock in code comments, README, and UI copy (never described as "the LLM" or
  "semantic embeddings").
- **No proxy/fake evaluation numbers, ever** — a direct, standing user correction. When a
  real judge model isn't configured, `ragas_eval.py` states that plainly instead of
  printing an approximate stand-in score.
- **AWS EKS/SageMaker scaffolding is explicitly "not deployed"** everywhere it's
  mentioned — another direct, standing user correction, checked via repo-wide grep before
  considering that phase of work done.

## Current codebase state

- **Tests**: 56 total (55 pass without any optional extra installed; 1 skips because it
  needs the optional `trulens-eval` package). 3 are `@pytest.mark.integration` (need a real
  reachable Postgres) and pass against `docker compose up postgres`.
- **Lint/types**: `ruff check .` and `mypy src` both clean across 35 source files, as of the
  last full verification pass (end of the "production-grade upgrade" phase).
- **CI** (`.github/workflows/ci.yml`): lint → type check → unit tests → integration tests →
  sample ingestion → retrieval comparison → eval smoke test → Docker image builds. No
  secrets required anywhere.
- **Docker**: four services (`postgres`, `mlflow`, `api`, `ui`), all with `HEALTHCHECK`
  directives; `api`/`ui` run as a non-root user; `.dockerignore` present.
- **Docs**: `README.md` (full technical write-up, the structure the user requested),
  `PROJECT_NOTES.md` (resume-accuracy reference — real measured numbers only, explicitly
  never to be treated as stale/estimated), `data/sample/README.md`,
  `infra/k8s/README.md`, `infra/sagemaker/README.md` (both stating "not deployed").
- **Zero-cost guarantee**: verified as of the last full-stack rebuild — `.env` present with
  every key/model field blank, full pipeline (ingest, ask a question, inspect trace) working
  in that state.

All of the above (tests, lint, types, CI steps, Docker health, zero-cost mode) was verified
against the actually-running stack at the end of the "production-grade upgrade" phase — not
assumed from reading the code.

## UI redesign — third pass (shipped and verified)

The Streamlit UI (`src/ui/app.py`, `.streamlit/config.toml`) went through three redesign
passes:

1. First redesign pass (light theme + gradient header) — shipped and verified.
2. Second redesign pass (dark navy + white glass cards) — shipped and verified, including
   a real bug fix (tab-selector contrast).
3. **Third redesign pass — shipped and verified.** The user rejected pass 2's result
   (described as looking like a generic bright-white "Streamlit demo," low-contrast text,
   oversized empty card rectangles, an awkwardly-floating chat input, emoji-style icons,
   and a sidebar that reads as a settings form rather than product navigation) and asked
   for a denser, fully dark "Bloomberg/FactSet-style AI research terminal" layout — a real
   layout/hierarchy redesign, not a re-skin.

   `src/ui/app.py` was rewritten end to end for this: dropped the white-card treatment
   entirely in favor of subtle dark elevated panels throughout (chat turns, citation cards,
   expanders all now `rgba(255,255,255,0.03-0.05)` on the navy background with thin
   borders and a left accent stripe, not bright white blocks); replaced every emoji icon
   with Streamlit's built-in Material icon support (`st.button`/`st.expander`'s `icon=`
   parameter, and `st.chat_message`'s `avatar` accepting the literal `"user"`/`"assistant"`
   for Streamlit's own built-in icons); restyled the sidebar with a small brand mark and
   compact single-column status rows instead of the earlier card grid; gave the chat input
   bar a solid (not fading-gradient) background matching the page and aligned its content
   width to the main column so it reads as docked rather than floating; compacted the hero
   header into a toolbar-style bar instead of a tall banner; and compacted the "Try asking"
   suggestion buttons.

   **Verification (live container + browser, completed):**
   - Fixed two real `ruff` E501 line-length violations in the tabs CSS block, caught only
     by actually running the linter — `ruff check` and `python -m py_compile` both clean.
   - `docker compose up --build -d ui` — all 4 services report `healthy`.
   - Material icon font (`Material Symbols Rounded`) confirmed *loaded and rendering* via
     `document.fonts` status, not just the `icon=` signature check from before.
   - Chat avatar `"user"`/`"assistant"` shorthand confirmed rendering as real icons
     (`face` / `smart_toy`) via live DOM inspection, not just a type check.
   - Sidebar confirmed rendering (brand mark, status rows, both action buttons). One real
     thing caught here: right after the rebuild, `stSidebar` was briefly missing from the
     DOM entirely — turned out to be a stale cached Streamlit script hash in the browser
     tab from before the rebuild, not a code bug; a hard reload fixed it.
   - Tab-selector fix confirmed carried over into the rewritten CSS: selected tab renders
     accent purple, unselected tabs render in the readable tertiary color, not the old
     invisible white-on-white bug.
   - Citation cards and chat bubbles confirmed using the intended subtle dark panels
     (`rgba(255,255,255,0.03-0.05)`) with a left accent stripe — no bright white cards.
   - Ran a full question end-to-end through the real mock-mode pipeline (click suggestion
     → API call → grounded answer with 5 citations → timing → Sources/Why-this-answer/
     Research-Trace tabs all populated).
   - No real console errors.
   - **One minor, non-blocking note left open:** `--text-tertiary` (`#6B7688`) measures
     ~4.2:1 contrast against the dark backgrounds — just under WCAG AA's 4.5:1 for normal
     text. It's used for intentionally de-emphasized metadata (status sub-labels,
     unselected tab text) and reads clearly in practice, not the invisible-text class of
     bug from the previous pass, but could be nudged lighter later if desired. (Resolved
     in pass 4, below — the tertiary tone was already being retuned for other reasons and
     landed at 5.54:1.)

## UI redesign — fourth pass (shipped and verified): "premium research product"

The user rejected pass 3 as still reading like generic AI-tool chrome — specifically,
everything wrapped in a bordered rounded rectangle ("rectangles inside rectangles"),
heavy borders on every element, boxy chat bubbles, a boxed gradient logo tile in both the
header and sidebar, and Streamlit's default chat avatars (a colorful default bot icon).
The brief, framed as "Bloomberg Terminal × modern institutional research platform ×
premium AI copilot," asked for hierarchy/whitespace/typography/separators instead of
more boxes or gradients, explicitly calling out: more spacious main area, fewer boxed
cards, a cleaner sidebar, a more distinctive hero, a real "research discovery" section
instead of three generic buttons, a report-like conversation view, AI/user distinction
without loud icons, consistent professional icons, financial numbers that stand out
typographically, more readable/organized source citations, and a stronger focal point —
while keeping all functionality identical.

`src/ui/app.py` was rewritten end to end again for this, this time changing both the CSS
and the HTML-generating Python (not just CSS, unlike pass 3):

- **Removed the boxed-card pattern everywhere.** No more `.citation-card`,
  `.status-panel`, `.app-header` box, or bordered chat-message bubbles. Replaced with a
  single consistent motif: thin hairline separators (`--hairline` / `--hairline-soft`,
  ~0.055–0.09 alpha white) between items, and a thin left accent rule only where a quote
  needs visual containment (citation excerpts, sidebar brand mark) — one visual language
  reused everywhere instead of ad hoc boxes.
- **Masthead header** replaced the boxed gradient toolbar: an uppercase accent-colored
  eyebrow ("Institutional Research Terminal"), a serif display headline (`Iowan Old
  Style`/`Palatino`/`Georgia` stack — the one deliberate typographic contrast point, sans
  everywhere else), a subtitle, and a flat inline status line (dot + text, no pill
  backgrounds) below a single hairline rule.
- **Sidebar** dropped the gradient logo tile for a thin accent-colored vertical rule next
  to the wordmark; the status panel box became a flat list with row-level hairlines only;
  action buttons became ghost buttons (no border, subtle hover fill only).
- **Research Discovery** replaced the three generic suggestion buttons with a numbered
  index list (CSS `counter()` on `st.container(key="discovery")`, verified live via
  `counter-reset`/`counter-increment` computed styles since pseudo-element `content` isn't
  directly readable through `getComputedStyle`), hairline-separated rows, and a
  hover-revealed arrow — reads as an editorial list, not a button row.
- **Conversation** dropped `st.chat_message`'s bordered/left-accent-striped box for
  transparent turns separated by a single top hairline; avatars switched from Streamlit's
  default "user"/"assistant" icons (the "colorful robot icon" complaint) to
  `:material/person:` / `:material/insights:`, shrunk and recolored to a single muted tone
  (user) / the one accent tone (assistant) with the background circle stripped entirely;
  added an explicit small-caps role label ("You" / "Research Desk") above each turn so
  role distinction comes from typography + one restrained accent color, not icon color.
  The "grounded" badge went from a filled pill to a minimal dot + label line.
- **Citations** went from stacked bordered cards to a numbered list (`01`, `02`, ...)
  with source name, inline metadata, and the excerpt set off only by a thin left rule —
  same hairline-list pattern as Research Discovery.
- **Financial figures** (dollar amounts, percentages, bare "N billion/million") are now
  wrapped in a `.stat` span with `font-variant-numeric: tabular-nums` and a light
  accent-tinted color, so key numbers read distinctly from surrounding prose without a
  background chip.

**Two real bugs caught during live verification (not visible from reading the code):**

1. **LaTeX/HTML collision.** The financial-figure highlighting injects raw
   `<span class="stat">...</span>` markup into markdown rendered with
   `unsafe_allow_html=True`. Streamlit's markdown pipeline also auto-renders `$...$` as
   LaTeX math, and the sample filing text contains literal `$` amounts (e.g.
   "$1.42 billion") — the dollar signs bracketing separate figures across the answer text
   got interpreted as math-mode delimiters, producing garbled italic-Unicode math glyphs
   with the literal `<span>`/`</span>` tags leaking through as visible text. Only found by
   actually asking a question and reading the rendered output — the code looked correct
   and passed lint/compile. Fixed by having `_highlight_figures()` replace every literal
   `$` with the `&#36;` HTML entity *after* wrapping figures in spans, which displays
   identically but removes the literal `$` character from the markdown source Streamlit's
   LaTeX detector scans.
2. **Regex boundary bug.** The percentage-matching branch of `FINANCIAL_FIGURE` was
   `(?:%|percent)\b` — but `\b` can never match immediately after `%` (a non-word char)
   when followed by whitespace or punctuation (both non-word), so every percentage in the
   corpus ("18%", "22%", "31%") silently failed to highlight while dollar amounts worked
   fine. Moved the `\b` inside the alternation to `(?:%|percent\b)` so it only guards
   against partial-word matches like "percentile", and confirmed the fix against sample
   sentences (including the percentile edge case) via a real regex test *and* by
   re-asking a live question and reading the resulting DOM's `span.stat` contents.

**Verification performed (live container + browser):**
- Fixed 11 `ruff` E501 line-length violations across the CSS and Python; `ruff check` and
  `python -m py_compile` both clean. (Ephemeral note: this container's image doesn't bake
  in `ruff`/`mypy` — a prior long-running dev container had them pip-installed by hand,
  which didn't survive a fresh image rebuild. Re-installed ephemerally each time a rebuilt
  container needed linting; this is a container-hygiene gap, not a project regression.)
- `docker compose up --build -d ui` — all 4 services healthy; confirmed via
  `fetch('/_stcore/health')` returning `"ok"` after the final rebuild (a batch of stale
  `ERR_EMPTY_RESPONSE` console entries from the container-restart window could otherwise
  have been misread as a live problem).
- Serif masthead headline, accent eyebrow, and flat status line confirmed via computed
  `font-family`/`color`/`border-top`.
- Research Discovery numbering confirmed via computed `counter-reset`/`counter-increment`
  (not just that the CSS parsed).
- Ran a real question end-to-end twice (once to catch the LaTeX bug, once after fixing
  it) — confirmed `span.stat` renders the correct highlighted figures
  (`$1.42 billion`, `18%`, `$312 million`, ...) with tabular-nums/accent styling and no
  leaked HTML or entity text anywhere in `document.body.innerText`.
- Citation list confirmed via DOM: numbered index, source name, metadata, thin left-rule
  excerpt, figures highlighted inside the excerpt too.
- Tab-selector fix (from pass 3) reconfirmed still correct after this rewrite.
- `--text-tertiary` contrast re-measured at 5.54:1 against the page background (up from
  4.2:1 in pass 3, now clearing WCAG AA), from `#808CA1` replacing the old `#6B7688`.
- No old boxed-card CSS classes (`.citation-card`, `.status-panel`, `.app-header`)
  remain anywhere in the live DOM.

## Working agreements established this session (worth preserving)

- Never fabricate metrics, evaluation scores, employment/education facts, or deployment
  claims — state plainly when something isn't available instead of approximating it.
- Verify claims against the live running system (containers, browser, actual command
  output) rather than treating "the code looks right" as equivalent to "it works" —
  several real bugs in this session were only caught this way.
- Keep the zero-cost/mock-mode path working after every change; treat it as a standing
  regression check, not a one-time property.
- When redesigning UI, verify actual DOM structure/selectors live before writing CSS
  against assumed class/testid names — assumptions here have caused real, silent bugs.
