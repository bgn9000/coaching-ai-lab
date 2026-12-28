import os
import fitz  # PyMuPDF
import re

PDF_DIR = "data/raw_pdfs"
TXT_DIR = "data/corpus"

# Création du dossier de destination s'il n'existe pas
os.makedirs(TXT_DIR, exist_ok=True)

def clean_text(text):
    """
    Fonction de nettoyage basique pour améliorer la qualité du RAG.
    Vous pourrez l'enrichir selon le format de vos livres (ex: regex pour enlever les numéros de page).
    """
    # Remplacer les multiples sauts de ligne par un double saut de ligne (paragraphe)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text

def process_pdfs():
    for filename in os.listdir(PDF_DIR):
        if not filename.lower().endswith(".pdf"):
            continue
            
        pdf_path = os.path.join(PDF_DIR, filename)
        txt_filename = os.path.splitext(filename)[0] + ".txt"
        txt_path = os.path.join(TXT_DIR, txt_filename)
        
        print(f"📄 Traitement de {filename}...")
        
        try:
            # Ouverture du PDF
            doc = fitz.open(pdf_path)
            full_text = []
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                # Extraction du texte (l'option "blocks" ou par défaut gère bien les paragraphes)
                text = page.get_text()
                full_text.append(text)
                
            # Assemblage et nettoyage
            final_text = clean_text("\n".join(full_text))
            
            # Sauvegarde en fichier .txt
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(final_text)
                
            print(f"✅ Succès : {len(doc)} pages extraites vers {txt_filename}")
            
        except Exception as e:
            print(f"❌ Erreur lors de la lecture de {filename} : {e}")

if __name__ == "__main__":
    process_pdfs()
    print("\nExtraction terminée ! Vous pouvez vérifier les fichiers dans data/corpus/")
