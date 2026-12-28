import json

# 1. Charger le fichier JSON brut (format instruction / input / output)
with open("data/dataset_orsc_raw.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# 2. Écrire le fichier au format JSONL ChatML (messages) compatible MLX
with open("data/dataset_orsc.jsonl", "w", encoding="utf-8") as f:
    for entry in data:
        chatml_entry = {
            "messages": [
                {"role": "system", "content": entry["instruction"].strip()},
                {"role": "user", "content": entry["input"].strip()},
                {"role": "assistant", "content": entry["output"].strip()}
            ]
        }
        f.write(json.dumps(chatml_entry, ensure_ascii=False) + "\n")

print(f"Conversion terminée : {len(data)} exemples enregistrés au format ChatML dans dataset_orsc.jsonl")
