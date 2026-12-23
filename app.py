import os
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

from rag import (
    chunk_text, embed_texts, retrieve_chunks, answer_question,
    SUPPORTED_EMBEDDING_MODEL, SUPPORTED_CHAT_MODEL
)

load_dotenv()
st.set_page_config(page_title="DocuMind AI", page_icon="📚", layout="wide")

st.title("📚 DocuMind AI")
st.caption("Ask questions about your documents. Answers are grounded in retrieved passages and include source references.")

with st.sidebar:
    st.header("Setup")
    st.write("Add your OpenAI API key to `.env` or enter it below.")
    entered_key = st.text_input("OpenAI API key", type="password", help="Used only for this app session; do not share or commit it.")
    st.caption(f"Embeddings: `{SUPPORTED_EMBEDDING_MODEL}`")
    st.caption(f"Answer model: `{SUPPORTED_CHAT_MODEL}`")
    st.divider()
    st.markdown("**Privacy note**")
    st.write("Uploaded files are processed in this Streamlit session. Text chunks are sent to the configured OpenAI API for embeddings and answering.")

api_key = entered_key or os.getenv("OPENAI_API_KEY", "")
if not api_key:
    st.info("Add an OpenAI API key in the sidebar or configure `OPENAI_API_KEY` in your `.env` file to begin.")
    st.stop()

client = OpenAI(api_key=api_key)

def extract_text(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        pages = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {page_number}]\n{text}")
        return "\n\n".join(pages)
    return uploaded_file.getvalue().decode("utf-8", errors="replace")

uploaded_files = st.file_uploader(
    "Upload documents (PDF, TXT, or Markdown)",
    type=["pdf", "txt", "md"],
    accept_multiple_files=True,
)

if "documents_signature" not in st.session_state:
    st.session_state.documents_signature = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "vectors" not in st.session_state:
    st.session_state.vectors = None
if "messages" not in st.session_state:
    st.session_state.messages = []

if uploaded_files:
    signature = tuple((f.name, f.size) for f in uploaded_files)
    if signature != st.session_state.documents_signature:
        with st.spinner("Reading documents and building the retrieval index..."):
            all_chunks = []
            for file in uploaded_files:
                try:
                    text = extract_text(file)
                    for i, chunk in enumerate(chunk_text(text), start=1):
                        all_chunks.append({
                            "text": chunk,
                            "source": file.name,
                            "chunk_id": i,
                        })
                except Exception as exc:
                    st.error(f"Could not read {file.name}: {exc}")
            if not all_chunks:
                st.warning("No readable text found. Scanned PDFs may need OCR before upload.")
                st.stop()
            try:
                vectors = embed_texts(client, [c["text"] for c in all_chunks])
            except Exception as exc:
                st.error(f"Embedding failed. Check your API key, network, and API access. Details: {exc}")
                st.stop()
            st.session_state.chunks = all_chunks
            st.session_state.vectors = vectors
            st.session_state.documents_signature = signature
            st.session_state.messages = []
        st.success(f"Indexed {len(all_chunks)} text chunks from {len(uploaded_files)} document(s).")
else:
    st.session_state.documents_signature = None
    st.session_state.chunks = []
    st.session_state.vectors = None
    st.session_state.messages = []

if st.session_state.chunks:
    st.subheader("Chat with your documents")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Retrieved sources"):
                    for source in message["sources"]:
                        st.markdown(f"**{source['source']} · chunk {source['chunk_id']}**")
                        st.write(source["text"])

    question = st.chat_input("Ask a question grounded in your uploaded documents...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating an answer..."):
                try:
                    retrieved = retrieve_chunks(
                        client, question, st.session_state.chunks,
                        st.session_state.vectors, top_k=4
                    )
                    answer = answer_question(client, question, retrieved)
                    st.markdown(answer)
                    with st.expander("Retrieved sources"):
                        for source in retrieved:
                            st.markdown(f"**{source['source']} · chunk {source['chunk_id']}**")
                            st.write(source["text"])
                    st.session_state.messages.append({
                        "role": "assistant", "content": answer, "sources": retrieved
                    })
                except Exception as exc:
                    st.error(f"Could not answer this question: {exc}")
                    st.caption("Check API access, billing/quota, and your network connection.")
else:
    st.write("Upload one or more documents above to build your private session index.")
