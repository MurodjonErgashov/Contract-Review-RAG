"""Web app.     uv run streamlit run app.py

Contract text and model output are shown with st.text / st.code, never as Markdown,
so a hostile document cannot inject links or images into the page.
"""
import json

import openai
import streamlit as st

from contract_rag import config, llm
from contract_rag.chunking import chunk
from contract_rag.data import load
from contract_rag.documents import read_text
from contract_rag.retrieval import Index

st.set_page_config(page_title="Contract review assistant", layout="wide")
st.title("Contract review assistant")
st.caption("Finds clauses and answers questions with quotes checked against the contract. "
           "A review aid, not legal advice.")


@st.cache_resource(show_spinner="Indexing the contract...", max_entries=20)
def build_index(name, text):
    return Index(chunk(text, name))


def show_citations(citations):
    for c in citations:
        st.caption(f"Section: {c['section'] or 'preamble'} · characters {c['start']}–{c['end']}")
        st.code(c["quote"], language=None, wrap_lines=True)


def run(action):
    """Turn expected failures into a readable message."""
    try:
        return action()
    except (llm.MissingKey, ValueError) as error:
        st.warning(str(error))
    except openai.OpenAIError as error:
        st.error(f"OpenAI call failed: {type(error).__name__}. Check the key, model name and your quota.")


contracts, clause_types = run(load) or st.stop()

with st.sidebar:
    st.header("Contract")
    source = st.radio("Source", ["CUAD sample", "Upload my own"])
    if source == "CUAD sample":
        samples = {c["title"]: c["text"] for c in contracts if c["split"] == "test"}
        name = st.selectbox("Contract", list(samples))
        text = samples[name]
    else:
        upload = st.file_uploader("PDF or text", type=["pdf", "txt"])
        if not upload:
            st.stop()
        name = upload.name
        text = run(lambda: read_text(name, upload.getvalue())) or st.stop()
    st.divider()
    st.caption(f"Model: {config.model()}")
    if not config.api_key():
        st.warning("No OpenAI key yet. Put yours in .env as GPT_API_KEY. Search still works.")
    st.caption("Ask and Extract send excerpts of this contract to OpenAI. Search stays on this computer.")

index = build_index(name, text)
ask_tab, extract_tab, search_tab, text_tab = st.tabs(["Ask", "Extract all clauses", "Search", "Full text"])

with ask_tab:
    question = st.text_input("Question", placeholder="Can either party terminate without cause?")
    if st.button("Ask", type="primary") and question:
        with st.spinner("Reading..."):
            reply = run(lambda: llm.answer(index, question))
        if reply:
            st.text(reply["answer"])
            show_citations(reply["citations"])
            if reply["rejected_quotes"]:
                st.caption(f"{reply['rejected_quotes']} quote(s) removed: not found in the contract.")

with extract_tab:
    chosen = st.multiselect("Clause types (empty means all 41)", list(clause_types))
    selected = {n: clause_types[n] for n in chosen} or clause_types
    if st.button(f"Extract {len(selected)} clause types ({len(selected)} API calls)"):
        with st.spinner("Extracting..."):
            results = run(lambda: llm.extract_all(index, selected))
        if results:
            st.session_state["results"] = (name, results)
    stored = st.session_state.get("results")
    if stored and stored[0] == name:
        results = stored[1]
        for status, label in (("found", "Found"), ("needs review", "Needs human review"), ("absent", "Not found")):
            group = [r for r in results if r["status"] == status]
            st.subheader(f"{label}: {len(group)}")
            for r in group:
                if status == "absent":
                    st.write(r["clause"])
                    continue
                with st.expander(r["clause"]):
                    show_citations(r["citations"])
                    if status == "needs review":
                        st.write("The model reported this clause but its quote could not be verified.")
        st.download_button("Download JSON", json.dumps(results, indent=2), "clauses.json", "application/json")

with search_tab:
    query = st.text_input("Search this contract (free, no API key)", placeholder="limitation of liability")
    if query:
        for c in index.search(query, 5):
            st.caption(f"Chunk {c.id} · {c.section or 'preamble'}")
            st.code(c.text, language=None, wrap_lines=True)

with text_tab:
    st.code(text, language=None, wrap_lines=True)
