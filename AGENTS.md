# Règles du projet coaching_ai_lab
- Langue : réponds toujours en français.
- Environnement Python : utilise uniquement `.venv/bin/python`.
- Ne modifie jamais les dossiers `./models` ni `./chroma_db`.
- Après toute modification d'un script Python, vérifie sa syntaxe avec `.venv/bin/python -m py_compile <fichier>`.
- N'invoque reviewer qu'une seule fois par tâche (pas de deuxième passe après correction).

## Revue de code obligatoire
- Après toute modification de fichier Python (`app_gui.py`, `app_gui_norag.py`, etc.) et après la vérification `py_compile`, invoque systématiquement le subagent `reviewer` sur `git diff` avant de conclure.
- Si `reviewer` signale un bug ou un point bloquant, corrige-le avant de rendre la main à l'utilisateur.
