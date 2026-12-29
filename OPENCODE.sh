#! /bin/bash
source .venv/bin/activate
mlx-openai-server launch \
  --model-type multimodal \
  --model-path ./models/Qwen4-35B-A3B-4bit \
  --port 8000
