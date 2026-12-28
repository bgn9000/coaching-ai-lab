import os
import re

CORPUS_DIR = "./data/corpus_md"

# Règles ciblées sur les blocs d'en-tête, pieds de page et métadonnées
PATTERNS_TO_REMOVE = [
    r"26\s+rue\s+Carnot",                  # Adresse physique
    r"92300\s+LEVALLOIS-PERRET",           # Ville/CP
    r"team@orscprogram\.com",              # Email de contact
    r"SIRET\s*:\s*\d+",                    # Numéro SIRET
    r"©\s*\d{4}.*CRR\s+Global",             # Bloc de Copyright avec année
    r"©\s*CRR\s+Global",                    # Variante Copyright
    r"CRR\s+Global\s+Inc\.\s*\|",          # Pied de page type "© 2020 CRR Global Inc. | ORSC..."
    r"^\s*Page\s+\d+\s+sur\s+\d+\s*$",     # Ligne isolée "Page X sur Y"
    r"\.{5,}\s*\d+",                       # Lignes de sommaire avec pointillés
]

def clean_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    cleaned_lines = []
    
    # 1. D'ABORD : Filtrage des lignes d'en-tête, de pied de page et de sommaire
    for line in lines:
        skip = False
        for pattern in PATTERNS_TO_REMOVE:
            if re.search(pattern, line, re.IGNORECASE):
                skip = True
                break
        if not skip:
            # 2. ENSUITE : Nettoyage des symboles parasites sur les lignes conservées
            cleaned_line = line.replace("™", "").replace("®", "").replace("©", "")
            cleaned_lines.append(cleaned_line)

    with open(file_path, "w", encoding="utf-8") as f:
        f.writelines(cleaned_lines)

if __name__ == "__main__":
    print("🧹 Nettoyage ordonné du corpus (filtrage puis suppression des symboles)...\n")
    count = 0
    for filename in os.listdir(CORPUS_DIR):
        if filename.endswith(".md"):
            clean_file(os.path.join(CORPUS_DIR, filename))
            print(f"  └─ Traité : {filename}")
            count += 1
    print(f"\n✅ {count} fichier(s) traité(s) !")
