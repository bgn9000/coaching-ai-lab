import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Configuration des chemins
FILE_PATH = "SystemsInspiredLeadership_FRENCH-6.25.25.md"
PERSIST_DIRECTORY = "./chroma_db"

print("📥 Chargement du fichier Markdown...")
loader = TextLoader(FILE_PATH, encoding="utf-8")
documents = loader.load()

# 2. Découpage intelligent (Chunking)
# On privilégie la séparation par titres Markdown (###, ##, #) pour garder les blocs cohérents
print("✂️ Découpage du texte en chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1800,
    chunk_overlap=300,
    separators=["\n#### ", "\n### ", "\n## ", "\n# ", "\n\n", "\n", " "]
)
chunks = text_splitter.split_documents(documents)
print(f"✅ {len(chunks)} chunks créés.")

# 3. Choix du modèle d'embedding local
# 'BAAI/bge-m3' ou 'sentence-transformers/all-MiniLM-L6-v2' (multilingue et rapide)
print("🧠 Chargement du modèle d'embedding local...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# 4. Création et sauvegarde dans ChromaDB
print("💾 Stockage et vectorisation dans ChromaDB...")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=PERSIST_DIRECTORY
)

print(f"🎉 Terminé ! La base vectorielle est sauvegardée dans '{PERSIST_DIRECTORY}'.")
