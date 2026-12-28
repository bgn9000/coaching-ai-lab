import json
import os
import random

# 1. Charger le fichier brut
with open("data/dataset_orsc_raw.json", "r", encoding="utf-8") as f:
    data = json.load(f)

formatted_data = []
for item in data:
    # Formatage au standard "messages" pour MLX / Qwen 2.5
    formatted_data.append({
        "messages": [
            {"role": "system", "content": item["instruction"].strip()},
            {"role": "user", "content": item["input"].strip()},
            {"role": "assistant", "content": item["output"].strip()}
        ]
    })

# Mélanger les données
random.seed(42)
random.shuffle(formatted_data)

# Découpage : 90 % entraînement, 10 % validation
split_idx = int(len(formatted_data) * 0.9)
train_data = formatted_data[:split_idx]
valid_data = formatted_data[split_idx:]

# Sauvegarde des fichiers .jsonl
with open("data/train.jsonl", "w", encoding="utf-8") as f:
    for entry in train_data:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

with open("data/valid.jsonl", "w", encoding="utf-8") as f:
    for entry in valid_data:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

print(f"Préparation terminée : {len(train_data)} exemples dans data/train.jsonl, {len(valid_data)} exemples dans data/valid.jsonl")
