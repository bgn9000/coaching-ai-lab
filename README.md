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

- Longueur max (tokens) : ton prompt ORSC vise 2 paragraphes courts + 1 question (~250 à 400 tokens réels), donc 1024 laisse une marge confortable sans jamais couper une réponse. Sur le 27B dense (plus lent), brider à 768 évite qu'il ne s'étale inutilement. (En mode `app_gui_norag.py` pour des échanges plus longs ou de l'analyse, tu peux monter à 1536 – 2048.)

## 📊 Benchmark des modèles locaux (MLX)

Évaluation réalisée sur **MacBook Pro M5 Pro (64 Go)** via `app_gui_norag.py` en mode **Assistant neutre** (sans RAG, température `0,6`, `enable_thinking=False`), sur 5 tests standardisés : logique, respect strict de contraintes négatives, extraction structurée en tableau Markdown, débogage/évolution Python avancé et rédaction professionnelle en français.

> **Note sur le test Code Python :** le test initial (bug d'argument mutable par défaut, réussi à 10/10 par tous les modèles) a été remplacé par un exercice plus discriminant sur une classe `TextHistory` injectée en pièce jointe : identification et correction de **4 bugs subtils** (attribut de classe mutable partagé, *off-by-one* `>=`, mutation de liste pendant itération, division par zéro) + ajout de **2 évolutions** (`add` robuste et `remove_containing` insensible à la casse) sous contrainte de format strict.

*Notes sur 10 (précision, respect des consignes et qualité du français) :*

| Modèle | Architecture | Logique | Contraintes | Extraction | Code Python | Rédaction | **Moyenne** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.5-27B-6bit`** | Dense 27B (6-bit) | 10 | 10 | 10 | 7,0 | 9 | **9,2** |
| **`Qwen3.8-27B-4bit`** | Dense 27B (4-bit) | 10 | 8,5 | 10 | 8,5 | 8,5 | **9,1** |
| **`Qwen4-35B-A3B-4bit`** | MoE 3B actifs (4-bit) | 9 | 5 | 10 | **10** | 9,5 | **8,7** |
| **`Qwen3.5-35B-A3B-6bit`** | MoE 3B actifs (6-bit) | 9 | 4 | 9,5 | 8,0 | 7,5 | **7,6** |
| **`Qwen3.8-27B-OptiQ-4bit`** | Dense 27B (OptiQ 4/8-bit) | 4 | 9 | 10 | 2,0 | 8,5 | **6,7** |

### Enseignements clés

* **Modèles denses (`27B`) vs MoE (`35B-A3B`) :** les architectures denses restent nettement plus fiables sur les contraintes strictes et négatives, ce qui maintient `Qwen3.5-27B-6bit` (9,2/10) et `Qwen3.8-27B-4bit` (9,1/10) en tête de la moyenne générale.
* **Roi du code Python :** `Qwen4-35B-A3B-4bit` (8,7/10 au global) est le **seul** modèle à décrocher 10/10 sur le nouveau test Python avancé, en repérant notamment le bug *off-by-one* (`>=`) manqué par tous les autres. Il est désormais **opérationnel dans OpenCode via `oMLX`** (~97 tok/s en génération, *tool calling* natif validé).
* **Limite de `Qwen3.5-27B-6bit` en code :** malgré son excellente rigueur générale, il rate 2 des 4 bugs subtils (`entries = []` partagé et `>=`) sur un exercice multi-contraintes, passant derrière `Qwen3.8-27B-4bit` (8,5/10) et `Qwen4-35B-A3B-4bit` (10/10) sur ce critère.
* **Cas de `OptiQ-4bit` :** éliminé (6,7/10), avec des décrochages sévères en logique (4/10) et en débogage sur fichier joint (2/10).

En résumé, on a sous les yeux le compromis exact des LLM modernes :
- MoE récent (`Qwen4-35B-A3B`) = ultra-rapide et redoutable sur les domaines très structurés et massivement entraînés (code, extraction, rédaction fluide).
- Dense (`Qwen3.5-27B-6bit`) = plus lent, mais beaucoup plus fiable dès que la consigne est inhabituelle, négative ou demande un contrôle global strict.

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

### Maintenance des moteurs MLX
```bash
pip install -U mlx-lm
brew upgrade jundot/omlx/omlx
```

### Lancer l'assistant de code local (OpenCode)
> **Mémoire unifiée & port `8000` :** penser à cliquer sur **🗑️ Décharger** dans Streamlit avant de lancer un serveur local, et ne lancer **qu'un seul** des deux scripts ci-dessous à la fois.

**Terminal 1 — Serveur local (à laisser ouvert pendant la session, `Ctrl + C` pour arrêter) :**

* **Option 1 (recommandée pour le code — `Qwen4-35B-A3B-4bit` via `oMLX`) :**
  ```bash
  ./OPENCODE_OMLX.sh
  ```
* **Option 2 (fallback — `Qwen3.5-27B-6bit` via `mlx-openai-server`) :**
  ```bash
  ./OPENCODE.sh
  ```

**Terminal 2 — Interface agentique OpenCode :**
```bash
cd ~/Desktop/coaching_ai_lab
opencode
```
*(Dans OpenCode, taper `/models` pour choisir **`Qwen4-35B-A3B-4bit`** — variant `default` — avec `oMLX`, ou **`qwen35`** avec `OPENCODE.sh`.)*

**Contrôle des modifications avant commit :**
```bash
git difftool -d   # Inspecter les changements de l'agent dans Meld
```

### Fichiers de configuration OpenCode
* **`OPENCODE_OMLX.sh`** : lance `oMLX` sur le port `8000` en exposant `./models` (utilisé pour `Qwen4-35B-A3B-4bit`, ~97 tok/s).
* **`OPENCODE.sh`** : lance `mlx-openai-server` sur le port `8000` avec `Qwen3.5-27B-6bit` (`--tool-call-parser qwen3_coder`, `--reasoning-parser qwen3_5`).
* **`opencode.json`** : connecte OpenCode au serveur local (`http://localhost:8000/v1`) avec les entrées `Qwen4-35B-A3B-4bit` et `qwen35`.
* **`AGENTS.md`** : règles suivies par l'agent (réponses en français, utilisation de `.venv/bin/python`, interdiction de toucher `./models` et `./chroma_db`, vérification `py_compile`).