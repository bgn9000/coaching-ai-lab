import os
import re

CORPUS_DIR = "./data/corpus_md"

PATTERNS_TO_REMOVE = [
    # Adresses et contacts
    r"26\s+rue\s+Carnot",
    r"92300\s+LEVALLOIS-PERRET",
    r"team@orscprogram\.com",
    r"SIRET\s*:\s*\d+",
    
    # Copyrights et éditeurs
    r"©\s*\d{4}.*CRR\s+Global",
    r"©\s*CRR\s+Global",
    r"CRR\s+Global\s+Inc\.\s*\|",
    r"BIRDS\s+Conseil",
    
    # Numérotation de pages
    r"^\s*Page\s+\d+\s+sur\s+\d+\s*$",
    r"^\s*Page\s+\d+\s*$",
    
    # Balises HTML générées par pymupdf4llm
    r"<!--\s*Start of picture text\s*-->",
    r"<!--\s*End of picture text\s*-->",
    r"<!--.*?-->",
    
    # Artefacts OCR et filigranes observés dans le DOJO
    r"cee\s+W°BIRDS",
    r"^\s*[@Q]ORSC.*$",
    r"^\s*OOESE\s*$",
    r"\.{5,}\s*\d+",
]

def clean_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    cleaned_lines = []
    
    for line in lines:
        skip = False
        for pattern in PATTERNS_TO_REMOVE:
            if re.search(pattern, line, re.IGNORECASE):
                skip = True
                break
        if not skip:
            cleaned_line = line.replace("™", "").replace("®", "").replace("©", "")
            cleaned_lines.append(cleaned_line)

    # Nettoyage des sauts de ligne multiples consécutifs
    content = "".join(cleaned_lines)
    content = re.sub(r"\n{3,}", "\n\n", content).strip()

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)

if __name__ == "__main__":
    print("🧹 Nettoyage ordonné et complet du corpus Markdown...\n")
    count = 0
    for filename in os.listdir(CORPUS_DIR):
        if filename.endswith(".md"):
            clean_file(os.path.join(CORPUS_DIR, filename))
            print(f"  └─ Traité : {filename}")
            count += 1
    print(f"\n✅ {count} fichier(s) nettoyé(s) !")
