import json

# 1. Charger le fichier JSON brut
with open("data/dataset_orsc_raw.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# 2. Écrire le fichier au format JSONL (une ligne par exemple)
with open("data/dataset_orsc.jsonl", "w", encoding="utf-8") as f:
    for entry in data:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

print(f"Conversion terminée : {len(data)} exemples enregistrés dans dataset_orsc.jsonl")
