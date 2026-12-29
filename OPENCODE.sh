#! /bin/bash
source .venv/bin/activate
mlx-openai-server launch \
  --model-type lm \
  --model-path ./models/Qwen3.5-35B-A3B-6bit \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3_5 \
  --port 8000
