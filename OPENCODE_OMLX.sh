#! /bin/bash
source .venv/bin/activate
omlx serve --model-dir ~/Desktop/coaching_ai_lab/models --port 8000 > logs/omlx_serve.log
