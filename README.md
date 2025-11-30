# SimpleRAG - Streamlit Frontend
This project provides a simple Streamlit UI for a RAG pipeline:
- Upload PDF or TXT (or use bundled sample)
- Build embeddings with SentenceTransformer
- Index with FAISS
- Retrieve and answer using OpenAI

How to run:
1. pip install -r requirements.txt
2. set environment variable OPENAI_API_KEY
   - Windows: setx OPENAI_API_KEY "your_key"
   - Linux/mac: export OPENAI_API_KEY="your_key"
3. streamlit run app.py
