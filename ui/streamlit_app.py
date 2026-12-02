import os
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://app:8000").rstrip("/")

st.set_page_config(page_title="Spotify Hybrid RAG AI Assistant", page_icon="🎧", layout="wide")
st.title("🎧 Spotify Hybrid RAG AI Assistant")
st.caption("Hybrid retrieval with FAISS (PDF vector search) + Neo4j Aura (knowledge graph) + LangChain & OpenAI")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Retrieval Controls")
    use_vector = st.checkbox("Use FAISS Vector Search", value=True)
    use_graph = st.checkbox("Use Neo4j Knowledge Graph", value=True)
    top_k = st.slider("Top-K Vector Chunks", min_value=1, max_value=10, value=4)

    st.divider()
    st.header("Backend Status")
    if st.button("Check /health"):
        try:
            resp = requests.get(f"{BACKEND_URL}/health", timeout=10)
            resp.raise_for_status()
            st.json(resp.json())
        except Exception as exc:
            st.error(f"Health check failed: {exc}")

    st.divider()
    st.header("Ingest PDF into FAISS & Neo4j")
    extract_graph = st.checkbox("Extract Graph Triples", value=True)
    uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded_pdf is not None and st.button("Ingest PDF"):
        with st.spinner("Processing PDF and updating indexes..."):
            try:
                files = {"file": (uploaded_pdf.name, uploaded_pdf.getvalue(), "application/pdf")}
                resp = requests.post(
                    f"{BACKEND_URL}/ingest-pdf",
                    params={"extract_graph": extract_graph},
                    files=files,
                    timeout=120,
                )
                resp.raise_for_status()
                st.success("PDF ingested successfully!")
                st.json(resp.json())
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

    st.divider()
    st.header("Ingest Raw Text")
    raw_source = st.text_input("Source label", value="spotify_notes")
    raw_text = st.text_area("Paste notes or facts", height=100)
    if raw_text.strip() and st.button("Ingest Text"):
        with st.spinner("Indexing text..."):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/ingest-text",
                    json={"text": raw_text, "source": raw_source, "extract_graph": extract_graph},
                    timeout=120,
                )
                resp.raise_for_status()
                st.success("Text ingested successfully!")
                st.json(resp.json())
            except Exception as exc:
                st.error(f"Text ingestion failed: {exc}")

    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            with st.expander("Retrieved Context (FAISS & Neo4j)"):
                st.write("**FAISS Vector Chunks:**")
                for item in msg.get("vector_contexts", []):
                    st.markdown(f"- {item}")
                st.write("**Neo4j Graph Relationships:**")
                for item in msg.get("graph_contexts", []):
                    st.markdown(f"- {item}")

if prompt := st.chat_input("Ask about Spotify data, playlists, artists, or ingested PDFs..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving from FAISS & Neo4j..."):
            try:
                payload = {
                    "query": prompt,
                    "top_k": top_k,
                    "use_vector": use_vector,
                    "use_graph": use_graph,
                }
                resp = requests.post(f"{BACKEND_URL}/chat", json=payload, timeout=120)
                resp.raise_for_status()
                data = resp.json()

                answer = data.get("answer", "")
                vec_ctx = data.get("vector_contexts", [])
                graph_ctx = data.get("graph_contexts", [])

                st.markdown(answer)
                with st.expander("Retrieved Context (FAISS & Neo4j)"):
                    st.write("**FAISS Vector Chunks:**")
                    for item in vec_ctx:
                        st.markdown(f"- {item}")
                    st.write("**Neo4j Graph Relationships:**")
                    for item in graph_ctx:
                        st.markdown(f"- {item}")

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "vector_contexts": vec_ctx,
                        "graph_contexts": graph_ctx,
                    }
                )
            except Exception as exc:
                err_msg = f"Request to backend failed: {exc}"
                st.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg})