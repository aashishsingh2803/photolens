# Model Caching Guide

This guide explains how Photo-Lens handles model downloads and caching to avoid re-downloading models every time containers restart.

## 📦 What Gets Downloaded?

Photo-Lens uses two AI models:

1. **LLaVA-1.5-7B** (~13GB) - For generating image descriptions
2. **CLIP-ViT-Large** (~1.7GB) - For generating embeddings

**Total**: ~15GB of model files

## 🔄 How Caching Works

### Before (Without Caching)
```
Container Start → Download 15GB → Load Model → Ready
                  ⬆️ SLOW (15-20 min on every restart!)
```

### After (With Caching)
```
Container Start → Read from Cache → Load Model → Ready
                  ⬆️ FAST (2-5 min)
```

## 🗂️ Cache Directory Structure

Models are cached in `./models/huggingface/`:

```
Photo-lens/
├── models/
│   └── huggingface/           # Hugging Face cache
│       ├── hub/               # Model files
│       │   ├── models--llava-hf--llava-1.5-7b-hf/
│       │   └── models--openai--clip-vit-large-patch14/
│       └── ...
```

This directory is mounted into all containers that need models:
- `llava-server` → Uses LLaVA + CLIP
- `photo-watcher` → Uses CLIP
- `photo-search-api` → Uses CLIP

## 📥 How to Pre-Download Models

### Method 1: Python Script (Local)

**Requirements**: Python 3.10+, pip

```bash
# Install dependencies
pip install torch transformers pillow

# Run download script
python download-models.py
```

**Pros**: 
- Fast if you already have Python
- See detailed progress

**Cons**: 
- Requires local Python installation

### Method 2: Docker Script (No Local Install)

**Requirements**: Only Docker

```bash
# Run download via temporary Docker container
bash download-models.sh
```

**Pros**: 
- No local Python needed
- Uses official Python image

**Cons**: 
- Slightly slower (pulls Python image first)

### Method 3: Let Containers Download (During Startup)

**Requirements**: Nothing

Just run `docker compose up -d` and models download automatically.

**Pros**: 
- No extra steps

**Cons**: 
- First startup takes 15-20 minutes
- Must wait before using the system

## 🔍 Verifying Cache

Check if models are cached:

```bash
# Check cache directory
ls -lh models/huggingface/hub/

# Should see directories like:
# models--llava-hf--llava-1.5-7b-hf/
# models--openai--clip-vit-large-patch14/
```

Check disk usage:

```bash
du -sh models/huggingface/
# Should show ~15GB if all models downloaded
```

## 🔧 Docker Compose Configuration

The `docker-compose.yml` mounts the cache directory:

```yaml
volumes:
  - ./models/huggingface:/root/.cache/huggingface
```

This path is where Hugging Face Transformers stores downloaded models by default.

## 🧹 Clearing Cache

If you need to re-download models (e.g., to update to newer versions):

```bash
# Stop containers
docker compose down

# Remove cache
rm -rf models/huggingface/

# Re-download
python download-models.py
# or
bash download-models.sh

# Restart
docker compose up -d
```

## 🚀 Performance Impact

| Scenario | First Start | Subsequent Starts |
|----------|-------------|-------------------|
| **With pre-download** | 2-5 min | 2-5 min |
| **Without pre-download** | 15-20 min | 2-5 min |

Models are loaded from cache, but still need to be loaded into RAM (2-5 min).

## 💾 Disk Space Requirements

| Component | Size |
|-----------|------|
| LLaVA-1.5-7B | ~13GB |
| CLIP-ViT-Large | ~1.7GB |
| **Total Cache** | **~15GB** |
| Docker Images | ~10GB |
| Milvus Data | Varies by photos |
| **Total Project** | **~25GB + photos** |

## 🔐 Network Requirements

Models are downloaded from Hugging Face:
- `huggingface.co` - Model hub
- CDN servers - Actual file downloads

**Firewall/Proxy**: Ensure these domains are accessible.

## ⚡ Speed Optimization Tips

### 1. Use SSD Storage
Store the `models/` directory on SSD for faster loading.

### 2. Increase RAM
More RAM = faster model loading:
- Minimum: 16GB
- Recommended: 32GB for smooth operation

### 3. Pre-download on Fast Connection
Download models on fast internet, then move to production:

```bash
# On fast machine
python download-models.py

# Copy to production server
rsync -avz models/ production:/path/to/Photo-lens/models/
```

## 🐛 Troubleshooting

### Models Not Loading from Cache

**Symptom**: Container downloads models every time

**Solutions**:

1. Check volume mount:
```bash
docker compose config | grep -A 5 volumes
```

2. Verify cache exists:
```bash
ls -la models/huggingface/hub/
```

3. Check permissions:
```bash
chmod -R 755 models/
```

### Partial Downloads

**Symptom**: Download interrupted, cache corrupted

**Solution**:
```bash
# Clear partial downloads
rm -rf models/huggingface/
# Re-download
python download-models.py
```

### Out of Disk Space

**Symptom**: "No space left on device"

**Solutions**:

1. Free up space:
```bash
# Remove unused Docker images
docker system prune -a

# Remove old volumes
docker volume prune
```

2. Use external drive:
```bash
# Mount external drive
# Update docker-compose.yml volume path
volumes:
  - /mnt/external/models/huggingface:/root/.cache/huggingface
```

### Slow Download Speed

**Solutions**:

1. Use `wget` with mirror (if available):
```bash
# Some regions have faster mirrors
export HF_ENDPOINT=https://hf-mirror.com
python download-models.py
```

2. Download in parts:
```python
# Modify download-models.py to download one model at a time
# Comment out CLIP download first, run LLaVA only
# Then uncomment and download CLIP
```

## 📝 Environment Variables

Control cache location:

```bash
# In docker-compose.yml or .env
HF_HOME=/path/to/cache              # Main cache directory
TRANSFORMERS_CACHE=/path/to/cache   # Transformers-specific
HF_DATASETS_CACHE=/path/to/cache    # Datasets (not used here)
```

## 🔄 Updating Models

To use newer model versions:

1. Update model names in code
2. Clear cache
3. Re-download:

```bash
# Update docker-compose.yml
MODEL_NAME=llava-hf/llava-1.5-13b-hf  # Example: use 13B instead

# Clear and re-download
rm -rf models/huggingface/
python download-models.py
docker compose up -d --build
```

## 🎯 Best Practices

1. ✅ **Always pre-download** in production
2. ✅ **Backup cache** before major updates
3. ✅ **Monitor disk space** regularly
4. ✅ **Use fast storage** (SSD) for cache
5. ✅ **Keep cache in .gitignore** (too large for git)

## 📊 Cache Statistics

Check what's in your cache:

```bash
# Count model files
find models/huggingface -type f | wc -l

# Largest files
find models/huggingface -type f -exec du -h {} \; | sort -rh | head -20

# Cache age
ls -lt models/huggingface/hub/ | head
```

---

**Pro Tip**: On slow connections, download models once on a fast network, then distribute the `models/` directory to other machines via USB drive or local file sharing! 🚀

