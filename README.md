| Critère | Qwen3.5-35B-A3B (4 bits) | Qwen4-35B-A3B (4 bits) | Qwen 3.8 27B (4 bits) | Qwen 3.8 27B (6 bits) |
|---|---|---|---|---|
| Conversation simple | 8,5 | 9 | 7 | 6,5 |
| Coach / sparring partner avec RAG | 7,5 | 8,5 | 8 | 8,5 |
| Génération de code | 7,5 | 9 | 8 | 8,5 |
| Résolution de problème après questionnement | 7,5 | 8,5 | 8 | 9 |
| Tâches d'agent (terminal, multi-étapes) | 7,5 | 9 | 6,5 | 7 |
| **Vitesse (10 = le plus rapide)** | 9,5 | 9 | 6 | 5 |
| **Mémoire (10 = la plus économe)** | 7 | 5 | 8 | 7 |

## Valeurs de référence

| Donnée | Qwen3.5-35B-A3B (4 bits) | Qwen4-35B-A3B (4 bits) | Qwen 3.8 27B (4 bits) | Qwen 3.8 27B (6 bits) |
|---|---|---|---|---|
| Vitesse mesurée sur M5 Pro | 76 tok/s (oMLX, 32K de contexte) [1] | pas de mesure | pas de mesure | pas de mesure |
| Vitesse sur M5 Max | 94,1 tok/s (llama.cpp) [1] | pas de mesure | 31 tok/s [2] | environ 26 tok/s (estimé) |
| Mémoire | environ 22 Go en pic [1] | environ 32-36 Go [3] | environ 17 Go  | environ 24 Go  |

