import os
import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
import tempfile
import PyPDF2

# Optional: try two OpenAI client styles
try:
    from openai import OpenAI
    OPENAI_CLIENT_STYLE = "openai_modern"
except Exception:
    import openai
    OPENAI_CLIENT_STYLE = "openai_legacy"

load_dotenv()
OPENAI_KEY = os.getenv("OPENAI_API_KEY", "")

st.set_page_config(page_title="SimpleRAG - Streamlit", layout="centered")
st.title("SmartDoc RAG Engine")
st.markdown("Upload a text file or PDF, index it, then ask questions.")

uploaded = st.file_uploader("Upload a PDF or text file", type=["pdf", "txt"], accept_multiple_files=False)
use_sample = st.checkbox("Use sample bundled document", value=True)

# Load embedder
@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedder = load_embedder()
index = None
chunks = []

def pdf_to_text(file_path):
    text = []
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for p in reader.pages:
            t = p.extract_text()
            if t:
                text.append(t)
    return "\n".join(text)

def chunk_text(text, chunk_size=400, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

if st.button("Process Document") or use_sample:
    text_content = ""

    if uploaded is not None:
        # Save uploaded file safely
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix)
        tfile.write(uploaded.read())
        tfile.close()  # Important fix: close file before reading!

        # Extract text
        if uploaded.name.lower().endswith(".pdf"):
            text_content = pdf_to_text(tfile.name)
        else:
            with open(tfile.name, "r", encoding="utf-8", errors="ignore") as fh:
                text_content = fh.read()

        # Safe delete (Windows sometimes locks, so ignore errors)
        try:
            os.remove(tfile.name)
        except PermissionError:
            pass

        st.success(f"Loaded file: {uploaded.name}")

    else:
        # Load sample
        path = Path("data/docs.txt")
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                text_content = f.read()
            st.info("Using sample document from data/docs.txt")
        else:
            st.error("No document uploaded and sample not found!")
            st.stop()

    if not text_content.strip():
        st.error("Document is empty or could not extract text.")
        st.stop()

    # Chunking
    chunks = chunk_text(text_content)
    st.write(f"Split into {len(chunks)} text chunks.")

    # Embeddings + FAISS index
    with st.spinner("Creating embeddings and building FAISS index..."):
        embeddings = embedder.encode(chunks)
        embeddings = np.array(embeddings).astype("float32")
        dim = embeddings.shape[1]

        idx = faiss.IndexFlatL2(dim)
        idx.add(embeddings)
        index = idx

    st.success("Indexing Complete! You can now ask questions.")

    # Save to session state
    st.session_state["chunks"] = chunks
    st.session_state["index"] = index
    st.session_state["embedder"] = embedder

# Q&A section
question = st.text_input("Ask a question from the document:")
topk = st.slider("Number of chunks to retrieve (k)", 1, 5, 3)

if st.button("Get Answer") and question.strip():
    if "chunks" not in st.session_state:
        st.error("No processed document found. Click 'Process Document' first.")
    else:
        chunks = st.session_state["chunks"]
        index = st.session_state["index"]

        q_emb = embedder.encode([question]).astype("float32")
        D, I = index.search(q_emb, topk)

        retrieved = [chunks[i] for i in I[0] if i < len(chunks)]
        context = "\n---\n".join(retrieved)

        st.write("### Retrieved Context")
        for i, r in enumerate(retrieved, 1):
            st.write(f"**Chunk {i}:** {r[:300]}{'...' if len(r) > 300 else ''}")

        prompt = f"""
Use the context below to answer the question accurately.

Context:
{context}

Question:
{question}
"""

        if not OPENAI_KEY:
            st.warning("OPENAI_API_KEY is NOT set.")
        else:
            try:
                if OPENAI_CLIENT_STYLE == "openai_modern":
                    client = OpenAI(api_key=OPENAI_KEY)
                    resp = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=512,
                    )
                    answer = resp.choices[0].message.content
                else:
                    openai.api_key = OPENAI_KEY
                    resp = openai.ChatCompletion.create(
                        model="gpt-4.1-mini",
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=512,
                    )
                    answer = resp.choices[0].message["content"]

                st.write("### Answer")
                st.write(answer)

            except Exception as e:
                st.error(f"LLM Error: {e}")
