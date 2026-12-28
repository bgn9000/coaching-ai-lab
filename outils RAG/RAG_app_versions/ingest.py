import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

CORPUS_DIR = "./data/corpus_md"

# 1. Chargement de TOUS les fichiers .md du dossier
documents = []
for filename in os.listdir(CORPUS_DIR):
    if filename.endswith(".md"):
        file_path = os.path.join(CORPUS_DIR, filename)
        print(f"📖 Chargement de : {filename}")
        loader = TextLoader(file_path, encoding="utf-8")
        documents.extend(loader.load())

print(f"\nTotal de fichiers chargés : {len(documents)}")

# 2. Découpage optimisé des chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1800,
    chunk_overlap=300,
    separators=["\n### ", "\n#### ", "\n## ", "\n# ", "\n\n", "\n", " "]
)
chunks = text_splitter.split_documents(documents)
print(f"Nombre de chunks générés au total : {len(chunks)}")

# 3. Vectorisation et récréation de ChromaDB
print("\n⏳ Ingestion dans la base vectorielle...")
embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)
print("✅ Ingestion terminée avec succès dans ./chroma_db !")
