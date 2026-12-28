import os
import pypdf

PDF_DIR = "./data/raw_pdfs"
OUTPUT_DIR = "./data/corpus_md"

os.makedirs(OUTPUT_DIR, exist_ok=True)

if not os.path.exists(PDF_DIR):
    print(f"❌ Le dossier {PDF_DIR} n'existe pas. Créez-le et déposez-y vos PDF.")
    exit()

pdf_files = [f for f in os.listdir(PDF_DIR) if f.endswith(".pdf")]

if not pdf_files:
    print(f"⚠️ Aucun fichier PDF trouvé dans {PDF_DIR}.")
    exit()

print(f"📂 {len(pdf_files)} manuel(s) détecté(s) dans {PDF_DIR}. Début de la conversion...\n")

for filename in pdf_files:
    pdf_path = os.path.join(PDF_DIR, filename)
    md_filename = os.path.splitext(filename)[0] + ".md"
    md_path = os.path.join(OUTPUT_DIR, md_filename)
    
    print(f"📖 Traitement de : {filename}")
    reader = pypdf.PdfReader(pdf_path)
    md_pages = []
    
    # 1. Extraction et nettoyage de toutes les pages du PDF
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        lines = text.split('\n')
        
        cleaned_lines = [
            line for line in lines 
            if "BIRDS Conseil" not in line 
            and "CRR Global" not in line 
            and "Page " not in line
        ]
        
        cleaned_text = "\n".join(cleaned_lines).strip()
        
        if cleaned_text:
            md_pages.append(f"<!-- PAGE {i+1} -->\n" + cleaned_text)
            
    # 2. ÉCRITURE UNIQUE (Hors de la boucle des pages)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# {os.path.splitext(filename)[0]}\n\n")
        f.write("\n\n---\n\n".join(md_pages))
        
    # 3. CONFIRMATION UNIQUE (Hors de la boucle des pages)
    print(f"   └─ ✅ Créé ({len(md_pages)} pages extraites) : {md_path}\n")

print(f"🎉 Conversion terminée ! Tous vos fichiers .md sont désormais réunis dans : {OUTPUT_DIR}")
