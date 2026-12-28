import re

INPUT_FILE = "data/corpus_md/SystemsInspiredLeadership_FRENCH-6.25.25.md"
OUTPUT_FILE = "data/corpus_md/SystemsInspiredLeadership_FRENCH-6.25.25_notables.md"

def convert_md_table_to_list(match):
    table_text = match.group(0)
    lines = [line.strip() for line in table_text.strip().split("\n") if line.strip()]
    
    if len(lines) < 3:
        return table_text  # Pas un tableau valide
        
    # Extraire les en-têtes (headers)
    headers = [h.strip() for h in lines[0].split("|")[1:-1]]
    
    # Ignorer la ligne de séparation (| --- | --- |)
    data_rows = lines[2:]
    
    formatted_output = []
    for row in data_rows:
        cells = [c.strip() for c in row.split("|")[1:-1]]
        if not cells or all(c == "" for c in cells):
            continue
        
        # Le premier élément devient le titre du bloc
        main_title = f"TTTT* **{headers[0]} : {cells[0]}**"
        formatted_output.append(main_title)
        
        # Les autres éléments deviennent des sous-puces
        for h, c in zip(headers[1:], cells[1:]):
            if c:
                formatted_output.append(f"  * **{h}** : {c}")
        formatted_output.append("") # Ligne vide pour aérer
        
    return "\n".join(formatted_output)

# Expression régulière pour détecter les tableaux Markdown
table_pattern = re.compile(r"(\|[^\n]+\|\n\|[\s:-|-]+\|\n(\|[^\n]+\|\n?)+)")

print(f"📖 Lecture de {INPUT_FILE}...")
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    content = f.read()

print("🔄 Conversion des tableaux en listes...")
new_content = table_pattern.sub(convert_md_table_to_list, content)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write(new_content)

print(f"✅ Fichier nettoyé sauvegardé sous '{OUTPUT_FILE}'.")
