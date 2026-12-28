## Comparatif des modèles locaux (MLX)

| Critère | `Qwen3.5-35B-A3B` (6-bit) | `Qwen3.8-27B` (4-bit) | `Qwen4-35B-A3B` (4-bit) |
| :--- | :---: | :---: | :---: |
| **Conversation simple** | 8,5 | 8 | **9** |
| **Coach / sparring avec RAG** | 8 | 8 | **8,5** |
| **Génération de code** | 7,5 | 8 | **9** |
| **Résolution de problème** | 7,5 | 8 | **8,5** |
| **Tâches d'agent (OpenCode)** | 7,5 | 7 | **9** |
| **Vitesse** *(10 = très rapide)* | 8,5 | 6 | **9** |
| **Économie mémoire** *(10 = léger)* | 5,5 | **8** | 5 |
| **Empreinte RAM estimée** | ~28–30 Go | ~16–18 Go | ~32–36 Go |
| **Note globale (/10)** | **7,5** | **7,5** | **8,5** |

## Rappel des commandes

### 1. Activer l'environnement Python
À lancer depuis la racine du projet avant toute autre commande :
```bash
cd ~/Desktop/coaching_ai_lab
source .venv/bin/activate

### Télécharger un modèle MLX (Hugging Face)
hf download mlx-community/<NOM_DU_MODELE> --local-dir ./models/<NOM_DU_MODELE>

### Lancer les interfaces Streamlit
Mode Compagnon ORSC (avec RAG ChromaDB)
python -m streamlit run app_gui.py

Mode Sparring Partner (direct, sans RAG)
python -m streamlit run app_gui_norag.py

### Maintenance du moteur MLX
pip install -U mlx-lm

