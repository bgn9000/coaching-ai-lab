# Guide Pratique : Pipeline RAG & Fine-Tuning LoRA (MLX / Apple Silicon)

Ce guide recense la procédure complète et stabilisée pour :
1. Reconstruire ou enrichir la base documentaire vectorielle (**ChromaDB**).
2. Entraîner (**LoRA / QLoRA**), évaluer et fusionner un nouveau modèle local avec **MLX**.
3. Intégrer le modèle final dans l'interface Streamlit (`app_gui.py`).

> **Principe clé :** Les adaptateurs LoRA ne sont **pas transférables** d'une architecture ou d'une taille de modèle à une autre (ex. 7B $\rightarrow$ 14B ou 32B). La valeur pérenne du projet réside dans ton **dataset** (`data/dataset_orsc_raw.json`) et ton **corpus Markdown** (`data/corpus_md/`).

---

## 1. Prérequis & Environnement (Apple Silicon)

### Vérifier l'architecture native ARM64
MLX exige un Python compilé nativement pour Apple Silicon (`arm64`, et non `x86_64` via Rosetta 2).

```bash
cd ~/Desktop/coaching_ai_lab
source .venv/bin/activate
python -c "import platform; print(platform.machine())"  # Doit afficher : arm64
```

### Dépendances principales
Si tu dois recréer l'environnement virtuel (ex. après déplacement du dossier) :

```bash
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install mlx mlx-lm "huggingface_hub[cli]" streamlit watchdog
pip install langchain langchain-chroma langchain-huggingface langchain-core chromadb sentence-transformers pymupdf4llm
```

### Authentification Hugging Face
Indispensable pour télécharger les modèles sans limitation de débit (utiliser la CLI moderne `hf`, et non l'ancienne `huggingface-cli`) :

```bash
hf auth login
```

---

## 2. Partie 1 — Construire ou mettre à jour le RAG (ChromaDB)

### Arborescence cible
```text
coaching_ai_lab/
├── data/
│   ├── raw_pdfs/          # PDF sources (livre, DOJO, manuels)
│   ├── corpus_md/         # Fichiers Markdown nettoyés
│   ├── dataset_orsc_raw.json
│   ├── train.jsonl        # Généré pour MLX (90 %)
│   └── valid.jsonl        # Généré pour MLX (10 %)
├── chroma_db/             # Base vectorielle persistante
├── models/                # Modèles MLX locaux (détectés par app_gui.py)
└── app_gui.py
```

### Étape 1 : Extraction PDF vers Markdown structuré
Utiliser **`pymupdf4llm`** (et non `pypdf`) pour conserver les titres `#`, `##`, `###` et les listes nécessaires au découpage sémantique :

```bash
python "outils RAG/extract_pdfs en md.py"
```

*Note : Pour les schémas visuels essentiels (ex. S-CI-R-E-S, Cap d'équipe, Toxines), remplacer manuellement le texte OCR brut par un bloc `[DESCRIPTION DU SCHÉMA : ...]` et convertir les tableaux complexes en listes à puces.*

### Étape 2 : Nettoyage du corpus
Exécuter le script de nettoyage pour supprimer les pieds de page, copyrights, balises HTML et scories OCR (toujours **filtrer les lignes d'abord**, puis nettoyer les symboles `™`, `®`, `©` sur les lignes conservées) :

```bash
python "outils RAG/clean_corpus.py"
```

### Étape 3 : Ingestion & Vectorisation (ChromaDB)
Paramètres validés pour le modèle d'embeddings multilingue `paraphrase-multilingual-MiniLM-L12-v2` (forcé sur **CPU** via `device='cpu'` pour réserver 100 % de la VRAM GPU à MLX) :
* **Chunking :** `chunk_size=1800`, `chunk_overlap=300`
* **Séparateurs :** `["\n# ", "\n## ", "\n### ", "\n#### ", "\n\n", "\n", " "]` (le `####` isole chaque définition de glossaire dans son propre chunk)
* **Filtre qualité :** exclusion des chunks $< 60$ caractères
* **Métrique :** distance **Cosine** (`collection_metadata={"hnsw:space": "cosine"}`)
* **Métadonnées :** `source_type="dojo"` pour le DOJO et *Systems Inspired Leadership*, `source_type="manuel"` pour les autres manuels.

```bash
rm -rf ./chroma_db
python "outils RAG/ingest.py"
```

### Étape 4 : Validation de la base
Vérifier que les requêtes clés (Troisième Entité, Toxines/Antidotes, 7 Métattitudes) remontent en position #1 avec une distance Cosine faible (idéalement $< 0,35$) :

```bash
python "outils RAG/test_db.py"
```

---

## 3. Partie 2 — Fine-Tuning LoRA d'un nouveau modèle (MLX)

### Étape 1 : Préparer le dataset au format ChatML (`messages`)
Le format `messages` (`system` / `user` / `assistant`) est le standard universel : MLX applique automatiquement le chat template du modèle cible (Qwen, Gemma, Llama, Mistral) sans rien réécrire.

**Bonnes pratiques pour le dataset :**
* Viser **150 à 250 exemples** de haute qualité.
* Inclure **10 à 15 % d'exemples « anti-sycophantie »** (refus de validation aveugle et refus de plan d'action prématuré) pour ancrer la posture de sparring.

Exécuter le script de préparation pour générer `data/train.jsonl` (90 %) et `data/valid.jsonl` (10 %) depuis `data/dataset_orsc_raw.json` :

```python
# Exemple minimal de prepare_json_data.py
import json, os, random

with open("data/dataset_orsc_raw.json", "r", encoding="utf-8") as f:
    data = json.load(f)

formatted = [
    {
        "messages": [
            {"role": "system", "content": item["instruction"].strip()},
            {"role": "user", "content": item["input"].strip()},
            {"role": "assistant", "content": item["output"].strip()},
        ]
    }
    for item in data
]

random.seed(42)
random.shuffle(formatted)
split_idx = int(len(formatted) * 0.9)

os.makedirs("data", exist_ok=True)
for path, subset in [("data/train.jsonl", formatted[:split_idx]), ("data/valid.jsonl", formatted[split_idx:])]:
    with open(path, "w", encoding="utf-8") as f:
        for entry in subset:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
```

```bash
python prepare_json_data.py
```

### Étape 2 : Lancer l'entraînement LoRA / QLoRA
Choisir un modèle de base MLX sur Hugging Face (`mlx-community/...`), de préférence en **8-bit** si ta RAM le permet (meilleure fidélité aux consignes et aux balises Regex qu'en 4-bit).

```bash
mlx_lm.lora \
  --model mlx-community/<NOM_DU_MODELE_BASE> \
  --train \
  --data ./data \
  --iters 200 \
  --batch-size 1 \
  --learning-rate 5e-6 \
  --mask-prompt \
  --save-every 50 \
  --adapter-path ./adapters_nouveau_modele
```

#### Paramètres clés à retenir
* **`--mask-prompt`** : calcule la perte uniquement sur les réponses de l'assistant (indispensable).
* **`--learning-rate 5e-6`** (ou `1e-5`) : assure une descente progressive sans figer les poids.
* **`--save-every 50`** : crée des checkpoints réguliers pour pouvoir revenir en arrière si le modèle sur-apprend.
* **Gestion du surapprentissage (*Overfitting*) :**
  * **Zone cible du `Train loss` : entre `0,15` et `0,25`**.
  * En dessous de `0,10` (ex. `0,011`), le modèle récite le dataset par cœur et devient rigide en conversation.
  * Tu peux interrompre l'entraînement à tout moment avec `Ctrl + C` dès que le *loss* atteint cette zone : les adaptateurs sauvegardés restent exploitables.
* **En cas de pic mémoire :** conserver `--batch-size 1` et ajouter `--max-seq-length 1024`.

### Étape 3 : Tester l'adaptateur avant fusion
Vérifier rapidement le comportement en ligne de commande :

```bash
mlx_lm.generate \
  --model mlx-community/<NOM_DU_MODELE_BASE> \
  --adapter-path ./adapters_nouveau_modele \
  --prompt "Depuis l'arrivée du nouveau directeur, plus personne ne prend la parole en réunion." \
  --max-tokens 250
```

### Étape 4 : Fusionner les adaptateurs (`mlx_lm.fuse`)
La fusion intègre définitivement les poids LoRA dans un dossier de modèle autonome.

> **Piège connu (`IncompleteSnapshotError`) :** Avant de fusionner, complète toujours le cache local Hugging Face (sinon `mlx_lm.fuse` bloque sur des fichiers annexes manquants comme `.gitattributes` ou `README.md`).

```bash
# 1. Compléter le cache local du modèle de base
hf download mlx-community/<NOM_DU_MODELE_BASE>

# 2. Fusionner directement dans ./models/ pour détection automatique par Streamlit
mlx_lm.fuse \
  --model mlx-community/<NOM_DU_MODELE_BASE> \
  --adapter-path ./adapters_nouveau_modele \
  --save-path ./models/<nom-de-ton-modele-final>
```

---

## 4. Partie 3 — Intégration & Maintenance

### Utilisation dans `app_gui.py`
Tout dossier placé dans `./models/` est automatiquement détecté dans le menu déroulant de la barre latérale :

```bash
python -m streamlit run app_gui.py
```

* Si tu entraînes un nouveau petit modèle dédié à l'Étape 1 (indexation RAG), mets à jour la variable `rag_model_path` dans `app_gui.py` (actuellement `./models/qwen7b-orsc-v2-8bit`).

### Ménage disque & archivage
* **Adaptateurs :** Une fois la fusion validée, le dossier `./adapters_...` n'est plus nécessaire pour l'exécution. Tu peux l'archiver en `.zip` (très léger) ou le supprimer.
* **Cache Hugging Face :** Nettoyer régulièrement les modèles de base qui ne servent plus :

```bash
hf cache ls
hf cache rm model/mlx-community/<NOM_DU_MODELE_INUTILE>
```