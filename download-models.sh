#!/bin/bash
# Download models using Docker (no local Python install needed)

set -e

echo "=========================================="
echo "Photo-Lens Model Download (via Docker)"
echo "=========================================="
echo ""
echo "This will download ~15GB of models"
echo ""

# Create models directory
mkdir -p models/huggingface

# Run download script in a temporary Python container
docker run --rm -it \
  -v "$(pwd)/models/huggingface:/root/.cache/huggingface" \
  -v "$(pwd)/download-models.py:/download.py" \
  python:3.10-slim \
  bash -c "pip install -q torch transformers pillow && python /download.py"

echo ""
echo "✓ Models downloaded successfully!"
echo "Now run: docker compose up -d"

