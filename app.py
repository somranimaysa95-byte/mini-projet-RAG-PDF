import streamlit as st
from utils import load_pdf_text, chunk_text, embed_chunks, build_faiss_index
from sentence_transformers import SentenceTransformer
import numpy as np

st.set_page_config(page_title="Moteur RAG PDF - Mayssa", layout="wide")
st.title("🔍 Moteur RAG PDF - Mayssa")

# 📎 Upload PDF
uploaded_file = st.file_uploader("📎 Upload ton PDF", type="pdf")
if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())
    pdf_path = "temp.pdf"
else:
    pdf_path = "sample.pdf"

# 📄 Chargement et découpage
text = load_pdf_text(pdf_path)
st.write(f"✅ Document chargé ({len(text)} caractères)")
chunks = chunk_text(text)
st.write(f"🧩 {len(chunks)} chunks générés")

# 🧠 Embedding & indexation
embeddings = embed_chunks(chunks)
index = build_faiss_index(np.array(embeddings))
model = SentenceTransformer("all-MiniLM-L6-v2")

# 🔍 Question utilisateur
query = st.text_input("Pose ta question sur le document :")

if query:
    q_embed = model.encode([query])
    D, I = index.search(np.array(q_embed), k=3)
    st.subheader("📄 Réponse contextuelle :")
    response_chunks = [chunks[i] for i in I[0]]
    for chunk in response_chunks:
        st.write(chunk)

    # 📥 Export réponse
    st.download_button(
        label="📥 Télécharger la réponse",
        data="\n\n".join(response_chunks),
        file_name="reponse.txt",
        mime="text/plain"
    )
