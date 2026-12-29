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
| **Température recommandée** | `0,6 – 0,7` | `0,5 – 0,6` | `0,6` |
| **Longueur max (tokens)** | `1024` | `768 – 1024` | `1024` |
| **Note globale (/10)** | **7,5** | **7,5** | **8,5** |

- Température : en 6-bit, Qwen3.5 encaisse très bien 0,7 pour un ton plus nuancé. En 4-bit, rester autour de 0,5 – 0,6 évite les petites coquilles de français et garde le modèle bien ancré dans les extraits RAG.

- Longueur max (tokens) : ton prompt ORSC vise 2 paragraphes courts + 1 question (~250 à 400 tokens réels), donc 1024 laisse une marge confortable sans jamais couper une réponse. Sur le 27B dense (plus lent), brider à 768 évite qu'il ne s'étale inutilement. (En mode app_gui_norag.py pour des échanges plus longs ou de l'analyse, tu peux monter à 1536 – 2048.)

## Rappel des commandes

### Activer l'environnement Python
À lancer depuis la racine du projet avant toute autre commande :
```bash
cd ~/Desktop/coaching_ai_lab
source .venv/bin/activate
```

### Télécharger un modèle MLX (Hugging Face)
```bash
hf download mlx-community/<NOM_DU_MODELE> --local-dir ./models/<NOM_DU_MODELE>
```

### Lancer les interfaces Streamlit
Mode Compagnon ORSC (avec RAG ChromaDB)
```bash
python -m streamlit run app_gui.py
```

Mode Sparring Partner (direct, sans RAG)
```bash
python -m streamlit run app_gui_norag.py
```

### Maintenance du moteur MLX
```bash
pip install -U mlx-lm
```

### Lancer l'assistant de code local (OpenCode)
> **Mémoire unifiée :** penser à cliquer sur **🗑️ Décharger** dans Streamlit avant de lancer le serveur MLX pour ne pas cumuler deux modèles en RAM.

**Terminal 1 — Serveur MLX (à laisser ouvert pendant la session, `Ctrl + C` pour arrêter) :**
```bash
./OPENCODE.sh
```

**Terminal 2 — Interface agentique OpenCode :**
```bash
cd ~/Desktop/coaching_ai_lab
opencode models   # Vérifier que mlx-local/qwen35 est listé
opencode
```

**Contrôle des modifications avant commit :**
```bash
git difftool -d   # Inspecter les changements de l'agent dans Meld
```

### Fichiers de configuration OpenCode
* **`OPENCODE.sh`** : lance `mlx-openai-server` sur le port `8000` avec `Qwen3.5-35B-A3B-6bit` (`--tool-call-parser qwen3_coder`, `--reasoning-parser qwen3_5`).
* **`opencode.json`** : connecte OpenCode au serveur local (`http://127.0.0.1:8000/v1`).
* **`AGENTS.md`** : règles suivies par l'agent (réponses en français, utilisation de `.venv/bin/python`, interdiction de toucher `./models` et `./chroma_db`, vérification `py_compile`).
