## Comparatif des modèles locaux (MLX)

## Comparatif des modèles locaux (MLX)

| Critère | `Qwen3.5-35B-A3B` (6-bit) | `Qwen3.8-27B` (4-bit) | `Qwen3.8-27B-GPTQ` (4-bit) | `Qwen4-35B-A3B` (4-bit) |
| :--- | :---: | :---: | :---: | :---: |
| **Conversation simple** | 8,5 | 8 | 8,5 | **9** |
| **Coach / sparring avec RAG** | 8 | 8 | 8,5 | **8,5** |
| **Génération de code** | 7,5 | 8 | 8,5 | **9** |
| **Résolution de problème** | 7,5 | 8 | 8,5 | **8,5** |
| **Tâches d'agent (OpenCode)** | 7,5 | 7 | 7,5 | **9** |
| **Vitesse** *(10 = très rapide)* | 8,5 | 6 | 6 | **9** |
| **Économie mémoire** *(10 = léger)* | 5,5 | **8** | **8** | 5 |
| **Empreinte RAM estimée** | ~28–30 Go | ~16–18 Go | ~16–18 Go | ~32–36 Go |
| **Température recommandée** | `0,6 – 0,7` | `0,5 – 0,6` | `0,5 – 0,6` | `0,6` |
| **Longueur max (tokens)** | `1024` | `768 – 1024` | `768 – 1024` | `1024` |
| **Note globale (/10)** | **7,5** | **7,5** | **8** | **8,5** |

- Température : en 6-bit, Qwen3.5 encaisse très bien 0,7 pour un ton plus nuancé. En 4-bit, rester autour de 0,5 – 0,6 évite les petites coquilles de français et garde le modèle bien ancré dans les extraits RAG.

- Longueur max (tokens) : ton prompt ORSC vise 2 paragraphes courts + 1 question (~250 à 400 tokens réels), donc 1024 laisse une marge confortable sans jamais couper une réponse. Sur le 27B dense (plus lent), brider à 768 évite qu'il ne s'étale inutilement. (En mode app_gui_norag.py pour des échanges plus longs ou de l'analyse, tu peux monter à 1536 – 2048.)

## 📊 Benchmark des modèles locaux (MLX)

Évaluation réalisée sur **MacBook Pro M5 Pro (64 Go)** via `app_gui_norag.py` en mode **Assistant neutre** (sans RAG, température `0,6`, `enable_thinking=False`), sur 5 tests standardisés : logique, respect strict de contraintes négatives, extraction structurée en tableau Markdown, débogage Python et rédaction professionnelle en français.

*Notes sur 10 (précision, respect des consignes et qualité du français) :*

| Modèle | Architecture | Logique | Contraintes | Extraction | Code Python | Rédaction | **Moyenne** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-27B-6bit`** | Dense 27B (6-bit) | 10 | 10 | 10 | 10 | 9 | **9,8** |
| **`Qwen3.8-27B-4bit`** | Dense 27B (4-bit) | 10 | 8,5 | 10 | 10 | 8,5 | **9,4** |
| **`Qwen4-35B-A3B-4bit`** | MoE 3B actifs (4-bit) | 9 | 5 | 10 | 10 | 9,5 | **8,7** |
| **`Qwen3.8-27B-OptiQ-4bit`** | Dense 27B (OptiQ 4/8-bit) | 4 | 9 | 10 | 10 | 8,5 | **8,3** |
| **`Qwen3.5-35B-A3B-6bit`** | MoE 3B actifs (6-bit) | 9 | 4 | 9,5 | 10 | 7,5 | **8,0** |

### Enseignements clés

* **Modèles denses (`27B`) vs MoE (`35B-A3B`) :** les architectures denses respectent nettement mieux les contraintes strictes et négatives (ex. mots interdits), alors que les modèles MoE (3B paramètres actifs par token) se font piéger malgré leur vitesse.
* **Meilleure précision globale :** `Qwen3.5-27B-6bit` (9,8/10) reste largement en tête, suivi par `Qwen3.8-27B-4bit` (9,4/10).
* **Meilleur compromis rapidité / qualité :** `Qwen4-35B-A3B-4bit` (8,7/10) se démarque côté MoE grâce à un français très naturel et un sans-faute en extraction et en code Python.
* **Cas de `OptiQ-4bit` :** bon sur les contraintes négatives (9/10), mais sa faute directe en logique (4/10) montre qu'il ne détrône pas `Qwen3.5-27B-6bit` ni même `Qwen3.8-27B-4bit`.
* **Cas du 8-bit (`Qwen3.8-27B-8bit`) :** écarté du tableau complet car trop lent à l'inférence, bien qu'il ait montré un bon sens critique en logique.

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
