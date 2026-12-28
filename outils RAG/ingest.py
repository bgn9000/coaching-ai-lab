import os
import shutil
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

CORPUS_DIR = "./data/corpus_md"
CHROMA_DIR = "./chroma_db"

# 1. Suppression de l'ancienne base
if os.path.exists(CHROMA_DIR):
    shutil.rmtree(CHROMA_DIR)

# 2. Chargement des documents avec catégorisation
documents = []
for filename in os.listdir(CORPUS_DIR):
    if filename.endswith(".md"):
        file_path = os.path.join(CORPUS_DIR, filename)
        print(f"📖 Chargement : {filename}")
        loader = TextLoader(file_path, encoding="utf-8")
        loaded_docs = loader.load()
        
        filename_lower = filename.lower()
        if "dojo" in filename_lower or "systemsinspiredleadership" in filename_lower:
            source_type = "dojo"
        else:
            source_type = "manuel"
            
        for doc in loaded_docs:
            doc.metadata["source_type"] = source_type
            
        documents.extend(loaded_docs)

# 3. Découpage basé sur les balises Markdown
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1800,
    chunk_overlap=300,
    separators=["\n# ", "\n## ", "\n### ", "\n#### ", "\n\n", "\n", " "]
)
raw_chunks = text_splitter.split_documents(documents)

# 4. Filtrage des blocs trop courts
cleaned_chunks = []
for chunk in raw_chunks:
    content = chunk.page_content.strip()
    if len(content) >= 60:
        chunk.page_content = content
        cleaned_chunks.append(chunk)

print(f"\n📊 Total : {len(cleaned_chunks)} chunks valides générés.")

# 5. Ingestion ChromaDB avec métrique Cosine
print("⏳ Ingestion dans la base vectorielle...")
embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")
vectorstore = Chroma.from_documents(
    documents=cleaned_chunks,
    embedding=embeddings,
    persist_directory=CHROMA_DIR,
    collection_metadata={"hnsw:space": "cosine"}
)
print("✅ Ingestion réussie dans ./chroma_db !")
