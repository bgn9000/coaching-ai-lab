import os
import pymupdf4llm

PDF_DIR = "data/raw_pdfs"
MD_DIR = "data/corpus_md" # Nouveau dossier pour nos fichiers Markdown

# Création du dossier de destination
os.makedirs(MD_DIR, exist_ok=True)

def convert_to_markdown():
    for filename in os.listdir(PDF_DIR):
        if not filename.lower().endswith(".pdf"):
            continue
            
        pdf_path = os.path.join(PDF_DIR, filename)
        md_filename = os.path.splitext(filename)[0] + ".md"
        md_path = os.path.join(MD_DIR, md_filename)
        
        print(f"🔄 Analyse et conversion de {filename}...")
        
        try:
            # C'est ici que la magie opère : extraction directe en Markdown
            md_text = pymupdf4llm.to_markdown(pdf_path)
            
            # Sauvegarde du fichier .md
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(md_text)
                
            print(f"✅ Succès : {md_filename} généré avec succès !")
            
        except Exception as e:
            print(f"❌ Erreur lors de la conversion de {filename} : {e}")

if __name__ == "__main__":
    convert_to_markdown()
    print("\nConversion terminée ! Retrouvez vos fichiers dans data/corpus_md/")
