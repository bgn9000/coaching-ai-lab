import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

PERSIST_DIRECTORY = "./chroma_db"

print("🧠 Chargement du modèle d'embedding...")
embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")

print("💾 Connexion à la base ChromaDB...")
vectorstore = Chroma(
    persist_directory=PERSIST_DIRECTORY, 
    embedding_function=embeddings
)

questions = [
    "Qu'est-ce que la Troisième Entité ?",
    "Quelles sont les 4 toxines relationnelles et leurs antidotes ?",
    "Quelles sont les sept métattitudes clefs ?",
    "Comment mettre l'objet du conflit devant les partenaires ?"
]

print("\n" + "="*60)
print("🔍 TEST 1 : RECHERCHE GLOBALE (Manuels + DOJO)")
print("="*60)

for q in questions[:2]:
    print(f"\n❓ QUESTION : {q}")
    # On récupère les 2 chunks les plus proches avec leur score de distance
    results = vectorstore.similarity_search_with_score(q, k=2)
    
    for i, (doc, score) in enumerate(results, 1):
        stype = doc.metadata.get("source_type", "Inconnu")
        source_file = os.path.basename(doc.metadata.get("source", "Fichier inconnu"))
        print(f"\n  📄 Extrait #{i} [Score : {score:.4f}] | Type: {stype.upper()} | Source: {source_file}")
        print("  " + "-"*50)
        # Affichage des 350 premiers caractères du chunk
        preview = doc.page_content[:350].replace('\n', ' ')
        print(f"  {preview}...\n")

print("\n" + "="*60)
print("🎯 TEST 2 : RECHERCHE FILTRÉE ASSISTANT (Filtre source_type = 'dojo')")
print("="*60)

for q in questions[2:]:
    print(f"\n❓ QUESTION : {q}")
    # Application du filtre metadata 'source_type'
    results = vectorstore.similarity_search_with_score(
        q, 
        k=2, 
        filter={"source_type": "dojo"}
    )
    
    for i, (doc, score) in enumerate(results, 1):
        stype = doc.metadata.get("source_type", "Inconnu")
        source_file = os.path.basename(doc.metadata.get("source", "Fichier inconnu"))
        print(f"\n  📄 Extrait #{i} [Score : {score:.4f}] | Type: {stype.upper()} | Source: {source_file}")
        print("  " + "-"*50)
        preview = doc.page_content[:350].replace('\n', ' ')
        print(f"  {preview}...\n")
