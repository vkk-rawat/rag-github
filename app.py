"""Streamlit interface for the local Ask My Docs index."""

import os

import streamlit as st
from dotenv import load_dotenv

from ask_my_docs import DEFAULT_INDEX_DIR, answer_question, load_embedding_model, load_index, retrieve


load_dotenv()
st.set_page_config(page_title="Ask My Docs", page_icon="📚")


@st.cache_resource(show_spinner="Loading the local embedding model…")
def get_embedder():
    return load_embedding_model()


st.title("Ask My Docs")
st.caption("Ask questions about the PDFs and text files in data/docs/.")

index_path = DEFAULT_INDEX_DIR / "index.faiss"
if not index_path.exists():
    st.info("There is no index yet. Add files to data/docs/, then run `python index_documents.py`.")
    st.stop()

try:
    vector_index, chunks = load_index(DEFAULT_INDEX_DIR)
except Exception as error:
    st.error(f"Could not load the local index: {error}")
    st.stop()

question = st.text_input("Your question", placeholder="How long do I have to submit expenses?")
ask = st.button("Ask", type="primary", disabled=not question.strip())

if ask:
    try:
        with st.spinner("Finding relevant passages…"):
            embedder = get_embedder()
            passages = retrieve(question.strip(), vector_index, chunks, embedder, top_k=4)

        if not passages:
            answer = "I couldn’t find that in the documents."
        elif not os.getenv("OPENAI_API_KEY"):
            answer = "Retrieval is ready. Set OPENAI_API_KEY to generate an answer from these passages."
        else:
            with st.spinner("Writing an answer from the retrieved passages…"):
                answer = answer_question(question.strip(), passages)
        st.subheader("Answer")
        st.markdown(answer)

        with st.expander("Retrieved passages", expanded=True):
            for number, passage in enumerate(passages, start=1):
                page = f" · page {passage.page}" if passage.page is not None else ""
                st.markdown(f"**[{number}] {passage.source}{page}** · similarity `{passage.score:.3f}`")
                st.write(passage.text)
    except Exception as error:
        st.error(f"Could not answer this question: {error}")

with st.sidebar:
    st.header("Local index")
    st.write(f"{len(chunks)} chunks loaded")
    st.caption("Rebuild after adding or changing documents: `python index_documents.py`")
    if not os.getenv("OPENAI_API_KEY"):
        st.caption("OPENAI_API_KEY is not set. Indexing and retrieval still work.")
