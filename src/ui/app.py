"""Streamlit chat UI for the AI Investment Research Assistant."""

import html
import json
import os
import re
import time

import requests
import streamlit as st
import streamlit.components.v1 as components

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
EXAMPLE_QUESTIONS = [
    ("monitoring", "What was Solara Dynamics' gross margin in fiscal 2025?"),
    ("groups", "What did Northbridge Robotics say about customer concentration?"),
    ("trending_up", "What full-year guidance did Solara give on its Q2 earnings call?"),
]
MODE_LABELS = {"openai": "OpenAI (GPT-4)", "local": "Local (Ollama)", "mock": "Mock LLM"}

# Matches dollar amounts, percentages, and bare "N billion/million/thousand" figures so
# they can be set in tabular numerals — deliberately narrow so it doesn't tag plain years
# or item numbers (e.g. "fiscal year 2025", "10-K") that happen to contain digits.
FINANCIAL_FIGURE = re.compile(
    r"(\$\s?\d[\d,]*(?:\.\d+)?\s?(?:billion|million|thousand|bn|mm)?\b"
    r"|\b\d[\d,]*(?:\.\d+)?\s?(?:%|percent\b)"
    r"|\b\d[\d,]*(?:\.\d+)?\s?(?:billion|million|thousand|basis points|bps)\b)",
    re.IGNORECASE,
)

st.set_page_config(
    page_title="AI Investment Research Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --accent: #6366F1;
        --accent-soft: rgba(99, 102, 241, 0.14);
        --accent-text: #C7D2FE;
        --hairline: rgba(255, 255, 255, 0.09);
        --hairline-soft: rgba(255, 255, 255, 0.055);
        --surface-hover: rgba(255, 255, 255, 0.035);
        --text-primary: #EDEFF5;
        --text-secondary: #9AA5B8;
        --text-tertiary: #808CA1;
        --success: #34D399;
        --warning: #FBBF24;
        --danger: #F87171;
        --serif: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
    }

    /* ---------- Page shell ---------- */
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(900px circle at 8% -10%, rgba(99, 102, 241, 0.10), transparent 45%),
            radial-gradient(700px circle at 100% 0%, rgba(59, 130, 246, 0.07), transparent 50%),
            #0B0F1A;
        background-attachment: fixed;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stBottomBlockContainer"] { max-width: 1180px; margin: 0 auto; }
    [data-testid="stBottom"] > div {
        background: #0B0F1A !important;
        border-top: 1px solid var(--hairline);
    }
    .block-container { padding-top: 2.4rem; max-width: 1180px; }

    html, body, [class*="css"] { color: var(--text-primary); }
    p, li, span { color: inherit; }

    ::-webkit-scrollbar { width: 9px; height: 9px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(99, 102, 241, 0.28); border-radius: 5px; }
    ::selection { background: rgba(99, 102, 241, 0.35); }

    .stat { font-variant-numeric: tabular-nums; font-weight: 600; color: var(--accent-text); }

    /* ---------- Sidebar: masthead + flat list, not a settings form ---------- */
    [data-testid="stSidebar"] {
        background: #0A0E18;
        border-right: 1px solid var(--hairline);
    }
    .sidebar-brand {
        display: flex; align-items: stretch; gap: 0.7rem;
        padding: 0.1rem 0 1.2rem; border-bottom: 1px solid var(--hairline); margin-bottom: 1.15rem;
    }
    .sidebar-brand-rule {
        width: 2.5px; border-radius: 2px; background: var(--accent); flex-shrink: 0;
    }
    .sidebar-brand-text strong {
        display: block; font-size: 0.87rem; color: var(--text-primary); font-weight: 600;
        letter-spacing: -0.01em;
    }
    .sidebar-brand-text span { font-size: 0.68rem; color: var(--text-tertiary); }

    .section-label {
        font-size: 0.67rem; text-transform: uppercase; letter-spacing: 0.1em;
        color: var(--text-tertiary); font-weight: 700; margin: 0 0 0.55rem;
    }

    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
        background: transparent !important;
        border: none !important;
        border-radius: 6px !important;
        color: var(--text-secondary) !important;
        font-weight: 500 !important;
        font-size: 0.84rem !important;
        padding: 0.5rem 0.55rem !important;
        justify-content: flex-start !important;
        box-shadow: none !important;
        transition: background 0.15s ease, color 0.15s ease;
    }
    [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover {
        background: var(--surface-hover) !important;
        color: var(--text-primary) !important;
    }

    /* ---------- Sidebar status list (flat rows, hairline separators only) ---------- */
    .status-group { margin: 0.35rem 0 1rem; }
    .status-row {
        display: flex; align-items: center; justify-content: space-between;
        padding: 0.5rem 0; border-bottom: 1px solid var(--hairline-soft);
        font-size: 0.8rem;
    }
    .status-row:last-child { border-bottom: none; }
    .status-row .label { display: flex; align-items: center; gap: 0.5rem; font-weight: 600; }
    .status-row .value { color: var(--text-tertiary); font-size: 0.71rem; }
    .status-dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }
    .status-dot.on { background: var(--success); box-shadow: 0 0 6px rgba(52, 211, 153, 0.6); }
    .status-dot.off { background: #45506B; }
    .status-dot.danger { background: var(--danger); box-shadow: 0 0 6px rgba(248, 113, 113, 0.6); }

    /* ---------- Masthead: editorial header, no box ---------- */
    .masthead { padding-bottom: 1.1rem; }
    .masthead .eyebrow {
        font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.16em;
        color: var(--accent); font-weight: 600; margin: 0 0 0.5rem;
    }
    .masthead h1 {
        font-family: var(--serif);
        font-size: 2.15rem; font-weight: 500; letter-spacing: -0.01em;
        color: var(--text-primary); margin: 0 0 0.4rem; line-height: 1.15;
    }
    .masthead .subtitle {
        font-size: 0.93rem; color: var(--text-secondary); margin: 0; max-width: 620px;
        line-height: 1.5;
    }

    .status-line {
        display: flex; flex-wrap: wrap; row-gap: 0.4rem; column-gap: 1.3rem; align-items: center;
        margin-top: 1.2rem; padding-top: 1.1rem; border-top: 1px solid var(--hairline);
    }
    .status-item {
        display: inline-flex; align-items: center; gap: 0.45rem;
        font-size: 0.76rem; color: var(--text-secondary); font-weight: 500;
    }
    .status-item .dot { width: 6px; height: 6px; border-radius: 50%; display: inline-block; }
    .dot-on { background: #4ADE80; }
    .dot-off { background: #45506B; }

    /* ---------- Research Discovery: an index, not buttons ---------- */
    .discovery-heading { margin: 1.6rem 0 0.15rem; }
    .discovery-heading .eyebrow {
        font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.14em;
        color: var(--accent); font-weight: 600; margin: 0 0 0.3rem;
    }
    .discovery-heading .hint {
        font-size: 0.83rem; color: var(--text-tertiary); margin: 0 0 0.3rem;
    }

    .st-key-discovery { margin-bottom: 0.5rem; }
    .st-key-discovery [data-testid="stElementContainer"]:has(button) {
        border-bottom: 1px solid var(--hairline-soft);
    }
    .st-key-discovery [data-testid="stElementContainer"]:has(button):last-of-type {
        border-bottom: none;
    }
    .st-key-discovery button {
        background: transparent !important; border: none !important; box-shadow: none !important;
        border-radius: 0 !important; padding: 0.95rem 0.1rem !important;
        display: flex !important; align-items: center !important;
        justify-content: flex-start !important;
        width: 100%; text-align: left !important; position: relative;
        color: var(--text-primary) !important; font-size: 0.93rem !important;
        font-weight: 400 !important;
        transition: background 0.15s ease, padding-left 0.15s ease;
    }
    .st-key-discovery button [data-testid="stIconMaterial"] {
        color: var(--accent) !important; font-size: 19px !important; margin-right: 0.9rem;
    }
    .st-key-discovery button::after {
        content: "→"; color: var(--accent); opacity: 0; margin-left: auto; padding-left: 0.6rem;
        transform: translateX(-4px); transition: opacity 0.15s ease, transform 0.15s ease;
    }
    .st-key-discovery button:hover {
        background: var(--surface-hover) !important; padding-left: 0.4rem !important;
    }
    .st-key-discovery button:hover::after { opacity: 1; transform: translateX(0); }

    /* ---------- Conversation: report-style turns, no chat bubbles ---------- */
    [data-testid="stChatMessage"] {
        background: transparent !important;
        border: none !important;
        border-top: 1px solid var(--hairline-soft) !important;
        border-radius: 0 !important;
        padding: 1.5rem 0 !important;
        margin-bottom: 0 !important;
        box-shadow: none !important;
    }
    [data-testid="stChatMessage"] [data-testid="stChatMessageAvatarUser"],
    [data-testid="stChatMessage"] [data-testid="stChatMessageAvatarAssistant"] {
        background: transparent !important; box-shadow: none !important;
        width: 22px !important; height: 22px !important; border-radius: 0 !important;
    }
    [data-testid="stChatMessageAvatarUser"] [data-testid="stIconMaterial"] {
        color: var(--text-tertiary) !important; font-size: 19px !important;
    }
    [data-testid="stChatMessageAvatarAssistant"] [data-testid="stIconMaterial"] {
        color: var(--accent) !important; font-size: 19px !important;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
        line-height: 1.75; font-size: 0.94rem; color: var(--text-primary); max-width: 74ch;
    }

    .role-label {
        font-size: 0.68rem; letter-spacing: 0.12em; text-transform: uppercase;
        color: var(--text-tertiary); font-weight: 700; margin: 0.1rem 0 0.6rem;
    }
    .role-label.assistant { color: var(--accent); }

    .meta-line {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.74rem; color: var(--text-tertiary); margin: 0.45rem 0 0.2rem;
    }

    .grounded-line {
        display: inline-flex; align-items: center; gap: 0.45rem;
        font-size: 0.71rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase;
        margin-bottom: 0.65rem;
    }
    .grounded-line .dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }
    .grounded-line.ok { color: #6EE7B7; }
    .grounded-line.ok .dot {
        background: var(--success); box-shadow: 0 0 6px rgba(52, 211, 153, 0.5);
    }
    .grounded-line.warn { color: #FCD34D; }
    .grounded-line.warn .dot {
        background: var(--warning); box-shadow: 0 0 6px rgba(251, 191, 36, 0.5);
    }

    /* ---------- Feedback row: thumbs + copy, ghost icon buttons ---------- */
    [class*="st-key-fbup_"] button, [class*="st-key-fbdown_"] button {
        background: transparent !important; border: none !important; box-shadow: none !important;
        padding: 0.3rem !important; min-height: 0 !important; border-radius: 6px !important;
    }
    [class*="st-key-fbup_"] button [data-testid="stIconMaterial"],
    [class*="st-key-fbdown_"] button [data-testid="stIconMaterial"] {
        color: var(--text-tertiary) !important; font-size: 17px !important;
    }
    [class*="st-key-fbup_"] button:hover, [class*="st-key-fbdown_"] button:hover {
        background: var(--surface-hover) !important;
    }
    [class*="st-key-fbup_"] button:hover [data-testid="stIconMaterial"],
    [class*="st-key-fbdown_"] button:hover [data-testid="stIconMaterial"] {
        color: var(--accent) !important;
    }
    /* Copy button lives inside an st.components.v1.html iframe and is styled inline
       there (see _COPY_BUTTON_TEMPLATE) since page-level CSS can't reach into it. */

    /* ---------- Expanders: no box, just a hairline and a label ---------- */
    [data-testid="stExpander"] {
        background: transparent !important;
        border: none !important;
        border-top: 1px solid var(--hairline-soft) !important;
        border-radius: 0 !important;
        box-shadow: none !important;
        margin-top: 0.5rem !important;
    }
    [data-testid="stExpander"] summary {
        color: var(--text-secondary) !important; font-weight: 600; font-size: 0.8rem;
        padding: 0.65rem 0 !important;
    }
    [data-testid="stExpander"] summary:hover { color: var(--text-primary) !important; }
    [data-testid="stExpander"] p, [data-testid="stExpander"] li {
        color: var(--text-secondary) !important; font-size: 0.85rem;
    }

    /* ---------- Citations: a numbered index, not stacked cards ---------- */
    .citation-list { margin-top: 0.2rem; }
    .citation-item {
        display: flex; gap: 1rem; padding: 0.95rem 0; border-bottom: 1px solid var(--hairline-soft);
    }
    .citation-item:last-child { border-bottom: none; }
    .citation-index {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.73rem; font-weight: 700; color: var(--accent); flex-shrink: 0;
        padding-top: 0.2rem;
    }
    .citation-body { min-width: 0; }
    .citation-source-row {
        display: flex; align-items: baseline; gap: 0.55rem; flex-wrap: wrap; margin-bottom: 0.3rem;
    }
    .citation-source { font-size: 0.83rem; font-weight: 600; color: var(--text-primary); }
    .citation-meta {
        font-size: 0.7rem; color: var(--text-tertiary);
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .citation-excerpt {
        color: var(--text-secondary); font-size: 0.84rem; line-height: 1.6;
        border-left: 2px solid var(--hairline); padding-left: 0.8rem;
    }

    /* ---------- Tabs (Research Trace) — live DOM uses <div data-testid="stTab"> ---------- */
    [data-testid="stTab"] { font-weight: 600; font-size: 0.8rem; }
    [data-testid="stTab"] p { color: var(--text-tertiary) !important; }
    [data-testid="stTab"][aria-selected="true"] p { color: var(--accent) !important; }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        background-color: var(--accent) !important;
    }

    [data-testid="stJson"] {
        background: #060911 !important; border: 1px solid var(--hairline) !important;
        border-radius: 6px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "history" not in st.session_state:
    st.session_state.history = []


def _fetch_ready() -> dict | None:
    """Hits /ready (not /health — that's liveness-only by design) for real dependency
    status. Normalizes the 503 case, where the readiness fields arrive nested under
    "detail" rather than at the top level."""
    try:
        response = requests.get(f"{API_BASE_URL}/ready", timeout=5)
        body = response.json()
        if response.status_code != 200 and isinstance(body.get("detail"), dict):
            return body["detail"]
        return body
    except requests.RequestException:
        return None


def _error_detail(exc: requests.RequestException) -> str:
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            detail = response.json().get("detail")
            if isinstance(detail, str):
                return detail
        except ValueError:
            pass
    return str(exc)


def _highlight_figures(text: str) -> str:
    """Wraps dollar amounts, percentages, and billion/million figures in a tabular-nums
    span so key numbers stand out from surrounding prose without a background chip.
    Neutralizes literal "$" afterward (as the harmless "&#36;" entity) since Streamlit's
    markdown renderer treats bare $...$ as LaTeX delimiters, which otherwise mangles any
    source text that happens to contain a stray dollar sign."""
    highlighted = FINANCIAL_FIGURE.sub(lambda m: f'<span class="stat">{m.group(0)}</span>', text)
    return highlighted.replace("$", "&#36;")


ready = _fetch_ready()


def _status_item(label: str, on: bool) -> str:
    dot_class = "dot-on" if on else "dot-off"
    return (
        f'<span class="status-item"><span class="dot {dot_class}"></span>'
        f"{html.escape(label)}</span>"
    )


status_items = []
if ready is None:
    status_items.append(_status_item("API unreachable", False))
else:
    mode = ready.get("llm_mode", "mock")
    status_items.append(_status_item(MODE_LABELS.get(mode, mode), mode != "mock"))
    status_items.append(_status_item("PostgreSQL", bool(ready.get("postgres"))))
    status_items.append(_status_item("Pinecone", bool(ready.get("pinecone_configured"))))
    is_ready = ready.get("status") == "ready"
    status_items.append(_status_item("Ready" if is_ready else "Not Ready", is_ready))

st.markdown(
    f"""
    <div class="masthead">
        <p class="eyebrow">Institutional Research Terminal</p>
        <h1>Investment Research Assistant</h1>
        <p class="subtitle">
            Source-backed research across filings, earnings calls &amp; financial reports
        </p>
        <div class="status-line">{"".join(status_items)}</div>
    </div>
    """,
    unsafe_allow_html=True,
)


def _status_row(label: str, sub: str, ok: bool, critical: bool) -> str:
    state = "on" if ok else ("danger" if critical else "off")
    return (
        f'<div class="status-row">'
        f'<span class="label"><span class="status-dot {state}"></span>{html.escape(label)}</span>'
        f'<span class="value">{html.escape(sub)}</span>'
        f"</div>"
    )


with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">'
        '<div class="sidebar-brand-rule"></div>'
        '<div class="sidebar-brand-text"><strong>Research Terminal</strong>'
        "<span>Investment Intelligence</span></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown('<p class="section-label">Data</p>', unsafe_allow_html=True)
    st.caption("Load the sample filings/transcripts into the vector store.")
    if st.button(
        "Ingest sample documents",
        icon=":material/upload_file:",
        use_container_width=True,
    ):
        with st.spinner("Ingesting..."):
            try:
                resp = requests.post(f"{API_BASE_URL}/ingest", timeout=120)
                resp.raise_for_status()
                result = resp.json()
                pinecone_note = (
                    f", {result['pinecone_ids']} in Pinecone"
                    if result["pinecone_enabled"]
                    else " (Pinecone not configured)"
                )
                skipped = result["documents_skipped"]
                st.success(
                    f"Documents loaded: {result['documents']} (skipped: {skipped}) · "
                    f"Chunks: {result['chunks']} · Embedded: {result['chunks_embedded']} · "
                    f"Duplicates skipped: {result['duplicates_skipped']} · "
                    f"{result['processing_time_seconds']}s\n\n"
                    f"PGVector: {result['pgvector_ids']} vectors upserted{pinecone_note}"
                )
            except requests.RequestException as exc:
                st.error(f"Ingestion failed: {_error_detail(exc)}")

    st.markdown('<p class="section-label">Session</p>', unsafe_allow_html=True)
    if st.button(
        "Clear conversation", icon=":material/delete_sweep:", use_container_width=True
    ):
        st.session_state.history = []
        st.rerun()

    st.markdown('<p class="section-label">System</p>', unsafe_allow_html=True)
    if ready is None:
        st.warning("API not reachable.")
    else:
        rows = "".join(
            [
                _status_row("API", "Live", True, critical=True),
                _status_row("PostgreSQL", "PGVector", bool(ready.get("postgres")), critical=True),
                _status_row(
                    "Pinecone",
                    "Configured" if ready.get("pinecone_configured") else "Optional",
                    bool(ready.get("pinecone_configured")),
                    critical=False,
                ),
                _status_row(
                    "MLflow",
                    "Tracking" if ready.get("mlflow_available") else "Unavailable",
                    bool(ready.get("mlflow_available")),
                    critical=False,
                ),
            ]
        )
        st.markdown(f'<div class="status-group">{rows}</div>', unsafe_allow_html=True)
        st.caption(f"LLM mode: {MODE_LABELS.get(ready.get('llm_mode', 'mock'), 'Mock')}")
        with st.expander("Raw status", icon=":material/data_object:"):
            st.json(ready)

    with st.expander("How it works", icon=":material/help:"):
        st.markdown(
            "1. **Planner** breaks your question into focused sub-queries\n"
            "2. **Research** retrieves matching chunks via hybrid search "
            "(PGVector + BM25 + optional Pinecone, fused with RRF)\n"
            "3. **Analysis** drafts an answer, citing every source it used\n"
            "4. **Critique** checks the answer only cites sources that were actually "
            "retrieved — and sends it back to Research once if not"
        )

    st.caption("Powered by LangGraph · LangChain · FastAPI · PGVector")


def _citation_meta_label(citation: dict) -> str:
    parts = []
    if citation.get("document_type"):
        parts.append(citation["document_type"])
    if citation.get("fiscal_year"):
        year_label = f"FY{citation['fiscal_year']}"
        if citation.get("quarter"):
            year_label = f"{citation['quarter']} {year_label}"
        parts.append(year_label)
    return " · ".join(parts)


def render_citations(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})", icon=":material/description:"):
        items = []
        for i, c in enumerate(citations, start=1):
            meta_label = _citation_meta_label(c)
            meta_html = (
                f'<span class="citation-meta">{html.escape(meta_label)}</span>'
                if meta_label
                else ""
            )
            excerpt = _highlight_figures(html.escape(c["excerpt"][:400]))
            items.append(
                f'<div class="citation-item">'
                f'<span class="citation-index">{i:02d}</span>'
                f'<div class="citation-body">'
                f'<div class="citation-source-row">'
                f'<span class="citation-source">{html.escape(c["source"])}</span>{meta_html}'
                f"</div>"
                f'<div class="citation-excerpt">{excerpt}</div>'
                f"</div></div>"
            )
        st.markdown(f'<div class="citation-list">{"".join(items)}</div>', unsafe_allow_html=True)


def render_meta(elapsed: float, sub_queries: list[str], citation_count: int) -> None:
    parts = [f"{elapsed:.2f}s"]
    if len(sub_queries) > 1:
        parts.append(f"{len(sub_queries)} sub-queries")
    parts.append(f"{citation_count} source{'s' if citation_count != 1 else ''}")
    meta_html = f'<div class="meta-line">{" &nbsp;·&nbsp; ".join(parts)}</div>'
    st.markdown(meta_html, unsafe_allow_html=True)
    if len(sub_queries) > 1:
        st.caption("Sub-queries: " + "; ".join(sub_queries))


_COPY_BUTTON_TEMPLATE = """
<div style="margin:0;padding:0;">
<button id="copy-btn" title="Copy answer" style="
    background:transparent;border:none;padding:6px;border-radius:6px;cursor:pointer;
    display:inline-flex;align-items:center;justify-content:center;color:#808CA1;
    transition:background .15s ease,color .15s ease;">
  <svg id="icon-copy" width="16" height="16" viewBox="0 0 24 24" fill="none"
      stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
    <rect x="9" y="9" width="13" height="13" rx="2"></rect>
    <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
  </svg>
  <svg id="icon-check" width="16" height="16" viewBox="0 0 24 24" fill="none"
      stroke="#6EE7B7" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"
      style="display:none;">
    <polyline points="20 6 9 17 4 12"></polyline>
  </svg>
</button>
<style>
  html, body { background: transparent !important; margin: 0; padding: 0; }
  #copy-btn:hover { background: rgba(255, 255, 255, 0.035); color: #6366F1; }
</style>
<script>
  const btn = document.getElementById('copy-btn');
  const iconCopy = document.getElementById('icon-copy');
  const iconCheck = document.getElementById('icon-check');
  const text = %s;
  function showCopied() {
    iconCopy.style.display = 'none';
    iconCheck.style.display = 'inline';
    setTimeout(function () {
      iconCopy.style.display = 'inline';
      iconCheck.style.display = 'none';
    }, 1500);
  }
  function legacyCopy() {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    try {
      document.execCommand('copy');
      showCopied();
    } catch (e) {
      /* Clipboard unavailable in this context; nothing more we can do client-side. */
    }
    document.body.removeChild(ta);
  }
  btn.addEventListener('click', function () {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(showCopied).catch(legacyCopy);
    } else {
      legacyCopy();
    }
  });
</script>
</div>
"""


def render_feedback_row(turn_id: int, answer_text: str) -> None:
    """Thumbs up/down (real Streamlit widgets, so the choice persists in session
    state and survives reruns) plus a copy button. The copy button is rendered via
    st.components.v1.html rather than st.markdown(unsafe_allow_html=True): Streamlit
    runs all unsafe_allow_html content through DOMPurify, which strips inline event
    handlers like onclick — confirmed live (the attribute vanished from the rendered
    DOM). Components render in a real iframe with genuine script execution instead."""
    feedback = st.session_state.setdefault("feedback", {})
    cols = st.columns([0.045, 0.045, 0.045, 0.865])
    with cols[0]:
        if st.button("", icon=":material/thumb_up:", key=f"fbup_{turn_id}", help="Helpful"):
            feedback[turn_id] = "up"
            st.toast("Thanks for your feedback.", icon=":material/check_circle:")
    with cols[1]:
        if st.button(
            "", icon=":material/thumb_down:", key=f"fbdown_{turn_id}", help="Not helpful"
        ):
            feedback[turn_id] = "down"
            st.toast("Thanks for your feedback.", icon=":material/check_circle:")
    with cols[2]:
        components.html(_COPY_BUTTON_TEMPLATE % json.dumps(answer_text), height=32)


def render_grounded_badge(grounded: bool) -> None:
    if grounded:
        badge = (
            '<div class="grounded-line ok"><span class="dot"></span>'
            "Grounded in retrieved sources</div>"
        )
    else:
        badge = (
            '<div class="grounded-line warn"><span class="dot"></span>'
            "Could not fully verify citations</div>"
        )
    st.markdown(badge, unsafe_allow_html=True)


def render_why_this_answer(trace: dict) -> None:
    with st.expander("Why this answer?", icon=":material/lightbulb:"):
        sub_queries = trace.get("sub_queries", [])
        st.markdown("**Sub-queries generated:**")
        for sq in sub_queries:
            st.markdown(f"- {sq}")

        retrieval = trace.get("retrieval", {})
        st.markdown(f"**Chunks retrieved:** `{retrieval.get('final_count', 0)}`")
        if retrieval.get("metadata_filter"):
            st.caption(f"Metadata filter applied: {retrieval['metadata_filter']}")

        cited_sources = sorted({c["source"] for c in trace.get("context_chunks", [])})
        st.markdown(
            "**Sources cited:** " + (", ".join(cited_sources) if cited_sources else "none")
        )

        critique = trace.get("critique", {})
        st.markdown(f"**Critique result:** {critique.get('reason', '')}")
        if critique.get("retry_required"):
            st.caption(f"Retried {trace.get('retry_count', 0)} time(s) before returning this.")


def render_research_trace(trace: dict) -> None:
    with st.expander("Research Trace", icon=":material/troubleshoot:"):
        tab_overview, tab_retrieval, tab_context, tab_generation, tab_critique, tab_perf = (
            st.tabs(["Overview", "Retrieval", "Context", "Generation", "Critique", "Performance"])
        )
        with tab_overview:
            st.json(
                {
                    "request_id": trace.get("request_id"),
                    "llm_mode": trace.get("llm_mode"),
                    "retry_count": trace.get("retry_count"),
                }
            )
        with tab_retrieval:
            st.json(trace.get("retrieval", {}))
        with tab_context:
            for chunk in trace.get("context_chunks", []):
                st.markdown(f"**{chunk['source']}**")
                st.caption(chunk["excerpt"][:300])
        with tab_generation:
            st.write("Sub-queries:", trace.get("sub_queries", []))
        with tab_critique:
            st.json(trace.get("critique", {}))
        with tab_perf:
            timings = trace.get("timings_ms", {})
            for stage in ("planner", "research", "analysis", "critique"):
                if stage in timings:
                    st.markdown(f"`{stage.capitalize():<12} {timings[stage]:>8.2f} ms`")
            st.markdown(f"**`{'Total':<12} {sum(timings.values()):>8.2f} ms`**")


def _render_turn_body(role: str, content: str) -> None:
    if role == "user":
        st.markdown('<p class="role-label">You</p>', unsafe_allow_html=True)
        st.markdown(content)
    else:
        st.markdown('<p class="role-label assistant">Research Desk</p>', unsafe_allow_html=True)
        st.markdown(_highlight_figures(content), unsafe_allow_html=True)


for turn_idx, turn in enumerate(st.session_state.history):
    avatar = ":material/person:" if turn["role"] == "user" else ":material/insights:"
    with st.chat_message(turn["role"], avatar=avatar):
        if turn["role"] == "assistant":
            render_grounded_badge(turn.get("grounded", True))
        _render_turn_body(turn["role"], turn["content"])
        if turn["role"] == "assistant" and "elapsed" in turn:
            render_meta(
                turn["elapsed"], turn.get("sub_queries", []), len(turn.get("citations", []))
            )
        if turn["role"] == "assistant":
            render_feedback_row(turn_idx, turn["content"])
        render_citations(turn.get("citations", []))
        if turn.get("trace"):
            render_why_this_answer(turn["trace"])
            render_research_trace(turn["trace"])

question = None

if not st.session_state.history:
    st.markdown(
        '<div class="discovery-heading"><p class="eyebrow">Research Discovery</p>'
        '<p class="hint">Start with a line of inquiry, or ask your own question below.</p></div>',
        unsafe_allow_html=True,
    )
    with st.container(key="discovery"):
        for icon, example in EXAMPLE_QUESTIONS:
            if st.button(
                example,
                icon=f":material/{icon}:",
                use_container_width=True,
                key=f"ex_{example}",
            ):
                question = example

typed_question = st.chat_input(
    "Ask a research question, e.g. 'What did Solara say about gross margin?'"
)
if typed_question:
    question = typed_question

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=":material/person:"):
        _render_turn_body("user", question)

    assistant_turn_idx = len(st.session_state.history)
    with st.chat_message("assistant", avatar=":material/insights:"):
        with st.spinner("Researching..."):
            try:
                start = time.perf_counter()
                resp = requests.post(
                    f"{API_BASE_URL}/research", json={"question": question}, timeout=120
                )
                elapsed = time.perf_counter() - start
                resp.raise_for_status()
                data = resp.json()
                render_grounded_badge(data["grounded"])
                _render_turn_body("assistant", data["answer"])
                render_meta(elapsed, data["sub_queries"], len(data["citations"]))
                render_feedback_row(assistant_turn_idx, data["answer"])
                render_citations(data["citations"])
                if data.get("trace"):
                    render_why_this_answer(data["trace"])
                    render_research_trace(data["trace"])
                st.session_state.history.append(
                    {
                        "role": "assistant",
                        "content": data["answer"],
                        "citations": data["citations"],
                        "grounded": data["grounded"],
                        "sub_queries": data["sub_queries"],
                        "elapsed": elapsed,
                        "trace": data.get("trace"),
                    }
                )
            except requests.RequestException as exc:
                error_message = f"Request failed: {_error_detail(exc)}"
                st.error(error_message)
                st.session_state.history.append({"role": "assistant", "content": error_message})
