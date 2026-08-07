"""Minimal Streamlit chat UI for the AI Investment Research Assistant."""

import os

import requests
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="AI Investment Research Assistant", page_icon="📊")
st.title("📊 AI Investment Research Assistant")
st.caption("Multi-agent, source-backed research over SEC filings and earnings call transcripts.")

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.subheader("Data")
    if st.button("Ingest sample documents"):
        with st.spinner("Ingesting..."):
            try:
                resp = requests.post(f"{API_BASE_URL}/ingest", timeout=120)
                resp.raise_for_status()
                st.success(resp.json())
            except requests.RequestException as exc:
                st.error(f"Ingestion failed: {exc}")

    st.subheader("System status")
    try:
        health = requests.get(f"{API_BASE_URL}/health", timeout=5).json()
        st.json(health)
    except requests.RequestException:
        st.warning("API not reachable yet.")

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("citations"):
            with st.expander("Sources"):
                for citation in turn["citations"]:
                    st.markdown(f"**{citation['source']}**")
                    st.caption(citation["excerpt"][:400])

question = st.chat_input("Ask a research question, e.g. 'What did Solara say about gross margin?'")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Researching..."):
            try:
                resp = requests.post(
                    f"{API_BASE_URL}/research", json={"question": question}, timeout=120
                )
                resp.raise_for_status()
                data = resp.json()
                st.markdown(data["answer"])
                if data["sub_queries"]:
                    st.caption("Sub-queries: " + "; ".join(data["sub_queries"]))
                citations = data["citations"]
                if citations:
                    with st.expander("Sources"):
                        for citation in citations:
                            st.markdown(f"**{citation['source']}**")
                            st.caption(citation["excerpt"][:400])
                st.session_state.history.append(
                    {"role": "assistant", "content": data["answer"], "citations": citations}
                )
            except requests.RequestException as exc:
                error_message = f"Request failed: {exc}"
                st.error(error_message)
                st.session_state.history.append({"role": "assistant", "content": error_message})
