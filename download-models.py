#!/usr/bin/env python3
"""
Model Download Script
Pre-downloads all required models for Photo-Lens to avoid runtime downloads.
"""

import os
import sys

# Set cache directory
cache_dir = os.path.join(os.path.dirname(__file__), "models", "huggingface")
os.makedirs(cache_dir, exist_ok=True)
os.environ['HF_HOME'] = cache_dir
os.environ['TRANSFORMERS_CACHE'] = cache_dir

print("=" * 60)
print("Photo-Lens Model Download Script")
print("=" * 60)
print(f"\nCache directory: {cache_dir}")
print("\nThis will download ~15GB of models. Please be patient!\n")
print("Models to download:")
print("  1. LLaVA-1.5-7B (~13GB)")
print("  2. CLIP-ViT-Large (~1.7GB)")
print("\n" + "=" * 60 + "\n")

try:
    from transformers import AutoProcessor, LlavaForConditionalGeneration, CLIPProcessor, CLIPModel
    import torch
except ImportError:
    print("ERROR: Required packages not installed.")
    print("\nInstall them with:")
    print("  pip install torch transformers pillow")
    sys.exit(1)

# Download LLaVA model
print("\n[1/2] Downloading LLaVA-1.5-7B model...")
print("-" * 60)
try:
    llava_model = "llava-hf/llava-1.5-7b-hf"
    print(f"Model: {llava_model}")
    print("Downloading processor...")
    processor = AutoProcessor.from_pretrained(llava_model, cache_dir=cache_dir)
    print("✓ Processor downloaded")
    
    print("\nDownloading model (this will take a while)...")
    model = LlavaForConditionalGeneration.from_pretrained(
        llava_model,
        cache_dir=cache_dir,
        low_cpu_mem_usage=True,
        torch_dtype=torch.float32
    )
    print("✓ LLaVA model downloaded successfully!")
    del model, processor  # Free memory
except Exception as e:
    print(f"✗ Error downloading LLaVA: {e}")
    sys.exit(1)

# Download CLIP model
print("\n[2/2] Downloading CLIP model...")
print("-" * 60)
try:
    clip_model = "openai/clip-vit-large-patch14"
    print(f"Model: {clip_model}")
    print("Downloading processor...")
    clip_processor = CLIPProcessor.from_pretrained(clip_model, cache_dir=cache_dir)
    print("✓ Processor downloaded")
    
    print("\nDownloading model...")
    clip_model_obj = CLIPModel.from_pretrained(clip_model, cache_dir=cache_dir)
    print("✓ CLIP model downloaded successfully!")
    del clip_model_obj, clip_processor  # Free memory
except Exception as e:
    print(f"✗ Error downloading CLIP: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("✓ All models downloaded successfully!")
print("=" * 60)
print(f"\nModels cached in: {cache_dir}")
print("\nYou can now run 'docker compose up -d' and the models will load instantly!")
print("\n" + "=" * 60)

