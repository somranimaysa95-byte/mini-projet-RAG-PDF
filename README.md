# 🔍 Moteur RAG PDF - Mayssa

Application **Streamlit** permettant la recherche contextuelle dans des documents PDF.  
Ce moteur utilise un pipeline **RAG (Retrieval-Augmented Generation)** basé sur :

- **SentenceTransformer** pour encoder les chunks de texte
- **FAISS** pour l’indexation vectorielle et la recherche par similarité
- **LangChain Text Splitters** pour découper le texte en segments exploitables
- **Streamlit** pour l’interface utilisateur interactive

---

## 🚀 Fonctionnalités

- 📎 Upload de PDF depuis l’interface
- 🧩 Découpage automatique du texte en chunks
- 🧠 Embedding des chunks avec `all-MiniLM-L6-v2`
- 🔍 Recherche contextuelle par question en langage naturel
- 📄 Affichage des passages pertinents du document
- 📥 Export des réponses en `.txt`

---

## 🧠 Stack technique

- Python ≥ 3.11
- Streamlit
- PyMuPDF (`fitz`)
- SentenceTransformers
- FAISS
- LangChain Text Splitters

---

## 📦 Installation

Clonez le dépôt et installez les dépendances :

```bash
git clone https://github.com/<ton-compte>/<nom-du-repo>.git
cd mini-projet-RAG-PDF
python -m venv .venv
.\.venv\Scripts\activate   # sous Windows
pip install -r requirements.txt
