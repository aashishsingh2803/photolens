# Photo-Lens Architecture

This document describes the architecture and technical design of Photo-Lens.

## System Overview

Photo-Lens is a microservices-based system for automated photo intelligence. It consists of four main services orchestrated via Docker Compose:

```
┌─────────────────────────────────────────────────────────────┐
│                        Docker Network                        │
│                                                              │
│  ┌──────────────┐      ┌──────────────┐                    │
│  │              │      │              │                    │
│  │ llava-server │      │   Milvus     │                    │
│  │   (Port      │      │  (Vector DB) │                    │
│  │    8000)     │      │   Port       │                    │
│  │              │      │   19530)     │                    │
│  └──────┬───────┘      └──────┬───────┘                    │
│         │                     │                             │
│         │                     │                             │
│  ┌──────▼──────────────────────▼─────┐                     │
│  │                                   │                     │
│  │      photo-watcher                │                     │
│  │   (Background Service)            │                     │
│  │                                   │                     │
│  └──────┬────────────────────────────┘                     │
│         │                                                   │
│         │                                                   │
│  ┌──────▼──────────────────────────────┐                   │
│  │                                     │                   │
│  │        SQLite Database              │                   │
│  │      (photos.db in /data)           │                   │
│  │                                     │                   │
│  └──────▲──────────────────────────────┘                   │
│         │                     ▲                             │
│         │                     │                             │
│  ┌──────┴─────────────────────┴─────┐                      │
│  │                                  │                      │
│  │     photo-search-api             │                      │
│  │      (Flask REST API)            │                      │
│  │       Port 8080                  │                      │
│  │                                  │                      │
│  └──────────────────────────────────┘                      │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## Service Descriptions

### 1. LLaVA Server

**Purpose**: Generate natural language descriptions of images using LLaVA (Large Language and Vision Assistant).

**Technology Stack**:
- Python 3.10
- PyTorch
- Transformers (Hugging Face)
- Flask web framework
- CUDA 11.8 (optional, for GPU acceleration)

**Key Features**:
- REST API with `/describe` endpoint
- Batch processing support
- Support for multiple input formats (upload, base64, file path)
- GPU acceleration with automatic CPU fallback
- Model caching for faster subsequent loads

**Endpoints**:
- `GET /health` - Health check
- `POST /describe` - Describe single image
- `POST /batch_describe` - Describe multiple images

**Model**: Uses `liuhaotian/llava-v1.5-7b-hf` (configurable)

### 2. Milvus Vector Database

**Purpose**: Store and search high-dimensional embeddings for semantic similarity.

**Technology Stack**:
- Milvus 2.4.2 (standalone mode)
- etcd (for metadata storage)
- MinIO (for object storage)

**Collections**:

1. **image_embeddings**
   - Dimension: 768 (CLIP large)
   - Metric: COSINE similarity
   - Index: IVF_FLAT
   - Stores: Image embeddings from CLIP

2. **text_embeddings**
   - Dimension: 768 (CLIP large)
   - Metric: COSINE similarity
   - Index: IVF_FLAT
   - Stores: Text description embeddings from CLIP

**Why Two Collections?**
- Allows searching across both visual and textual domains
- Enables hybrid search combining image and text matches
- Better performance for specific query types

### 3. Photo Watcher

**Purpose**: Background service that monitors directories, processes new images, and maintains the database.

**Technology Stack**:
- Python 3.10
- PyTorch + CLIP
- pymilvus (Milvus client)
- SQLite3
- Pillow (image processing)

**Workflow**:

```
┌─────────────────┐
│  Scan dirs      │
│  every 60s      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Detect new/     │
│ deleted files   │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────┐
│ For each new image:                 │
│ 1. Load image                       │
│ 2. Extract EXIF data                │
│ 3. Call LLaVA → get description     │
│ 4. Generate CLIP image embedding    │
│ 5. Generate CLIP text embedding     │
│ 6. Store in Milvus (both)           │
│ 7. Store metadata in SQLite         │
└─────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│ For each deleted image:             │
│ 1. Get photo_id from SQLite         │
│ 2. Delete from Milvus collections   │
│ 3. Delete from SQLite               │
└─────────────────────────────────────┘
```

**Key Features**:
- Configurable polling interval
- Multiple directory monitoring
- File hash computation for deduplication
- EXIF metadata extraction
- Automatic retry on failures
- Comprehensive logging

### 4. Photo Search API

**Purpose**: REST API for searching photos using text or image queries.

**Technology Stack**:
- Python 3.10
- Flask web framework
- PyTorch + CLIP
- pymilvus
- SQLite3

**Endpoints**:

1. `GET /` - API information
2. `GET /health` - Health check
3. `GET /stats` - Collection statistics
4. `POST /search/text` - Search by text description
5. `POST /search/image` - Search by image upload
6. `GET /search/similar/<photo_id>` - Find similar photos

**Search Algorithm**:

```
Input: Text or Image
│
▼
Generate CLIP embedding (768-dim)
│
▼
Search both collections in parallel
├─ Image embeddings
└─ Text embeddings
│
▼
Merge results (keep best score per photo)
│
▼
Filter by threshold
│
▼
Limit to top-k results
│
▼
Fetch metadata from SQLite
│
▼
Return JSON response
```

**Why Search Both Collections?**
- Text queries match well against text embeddings (descriptions)
- Image queries match well against image embeddings
- Hybrid search provides better coverage
- Allows finding photos by either appearance or context

## Data Models

### SQLite Schema

```sql
CREATE TABLE photos (
    photo_id TEXT PRIMARY KEY,           -- MD5 hash of file path
    file_path TEXT UNIQUE NOT NULL,      -- Absolute path to image
    description TEXT,                    -- LLaVA-generated description
    created_at TIMESTAMP,                -- When first indexed
    updated_at TIMESTAMP,                -- Last update
    file_size INTEGER,                   -- File size in bytes
    width INTEGER,                       -- Image width
    height INTEGER,                      -- Image height
    exif_data TEXT,                      -- JSON-encoded EXIF
    image_embedding_id TEXT,             -- ID in Milvus image collection
    text_embedding_id TEXT,              -- ID in Milvus text collection
    file_hash TEXT                       -- SHA256 hash of file content
);

CREATE INDEX idx_file_path ON photos(file_path);
CREATE INDEX idx_photo_id ON photos(photo_id);
```

### Milvus Schema

```python
# Both collections have the same schema
{
    "fields": [
        {
            "name": "id",
            "type": "VARCHAR",
            "max_length": 64,
            "is_primary": True
        },
        {
            "name": "photo_id",
            "type": "VARCHAR",
            "max_length": 64
        },
        {
            "name": "embedding",
            "type": "FLOAT_VECTOR",
            "dim": 768
        }
    ]
}
```

## Embedding Pipeline

### Image Embedding

```
Image (PIL) → CLIP Processor → CLIP Vision Encoder → L2 Normalize → 768-dim vector
```

### Text Embedding

```
Text (str) → CLIP Tokenizer → CLIP Text Encoder → L2 Normalize → 768-dim vector
```

**Why CLIP?**
- Joint vision-language model
- Pre-trained on 400M image-text pairs
- Embeddings are comparable across modalities
- State-of-the-art for zero-shot image classification
- Large variant (patch14) provides good quality

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `IMAGES_DIR` | `./images` | Host directory with photos |
| `WATCH_DIRS` | `/images` | Container paths to monitor |
| `POLL_INTERVAL` | `60` | Seconds between scans |
| `LLAVA_MODEL` | `liuhaotian/llava-v1.5-7b-hf` | LLaVA model |
| `DEVICE` | `cuda` | PyTorch device (cuda/cpu) |
| `LOG_LEVEL` | `INFO` | Logging level |
| `DB_PATH` | `/data/photos.db` | SQLite database path |
| `MILVUS_HOST` | `milvus` | Milvus hostname |
| `MILVUS_PORT` | `19530` | Milvus port |

### Volume Mounts

```yaml
volumes:
  - ./images:/images          # Photos (shared across services)
  - ./data:/data              # SQLite database
  - ./volumes/milvus:/var/lib/milvus  # Milvus data
  - ./volumes/etcd:/etcd      # etcd data
  - ./volumes/minio:/minio_data  # MinIO data
```

## Performance Considerations

### Model Sizes

| Model | Size | VRAM | RAM | Speed |
|-------|------|------|-----|-------|
| LLaVA 7B | ~14GB | 8GB | 16GB | ~5s/image |
| LLaVA 13B | ~26GB | 16GB | 32GB | ~10s/image |
| CLIP Large | ~1.7GB | 2GB | 4GB | ~50ms/image |

### Bottlenecks

1. **LLaVA inference** - Slowest step (seconds per image)
2. **CLIP embeddings** - Fast (milliseconds)
3. **Milvus search** - Very fast (milliseconds)
4. **SQLite queries** - Negligible

### Optimization Strategies

1. **Batch Processing**: Process multiple images in parallel
2. **GPU Utilization**: Use CUDA for all models
3. **Caching**: Models cached in memory after first load
4. **Indexing**: Milvus IVF_FLAT for fast approximate search
5. **Polling**: Configurable interval to reduce overhead

## Scaling Considerations

### Horizontal Scaling

- **LLaVA Server**: Can run multiple instances with load balancer
- **Photo Watcher**: Should be singleton per directory to avoid race conditions
- **Search API**: Stateless, can run multiple instances
- **Milvus**: Can deploy in cluster mode for large datasets

### Vertical Scaling

- **GPU**: Multiple GPUs can be allocated to services
- **RAM**: Increase for larger models and batch sizes
- **Storage**: SSD recommended for Milvus data

### Large Deployments

For 100K+ photos:
- Use Milvus cluster mode
- Deploy multiple LLaVA instances
- Consider PostgreSQL instead of SQLite
- Implement caching layer (Redis)
- Add message queue (RabbitMQ/Kafka) for async processing

## Security Considerations

1. **File Path Validation**: Prevents directory traversal attacks
2. **Upload Size Limits**: 16MB max to prevent DoS
3. **No External Network**: All services internal to Docker network
4. **Read-only Mounts**: Image directory mounted read-only where possible
5. **No Authentication**: Add reverse proxy with auth for production

## Monitoring and Debugging

### Logs

All services log to stdout/stderr, accessible via:
```bash
docker-compose logs -f [service-name]
```

### Health Checks

- LLaVA Server: `http://localhost:8000/health`
- Search API: `http://localhost:8080/health`
- Milvus: Built-in health check on port 9091

### Metrics

- Photo count: Via `/stats` endpoint
- Processing rate: Check watcher logs
- Search latency: Flask request logs

## Future Enhancements

1. **Real-time Monitoring**: Use inotify instead of polling
2. **Face Recognition**: Add face detection and clustering
3. **Object Detection**: Add bounding boxes for detected objects
4. **Duplicate Detection**: Use perceptual hashing
5. **Web UI**: Add React/Vue frontend for browsing
6. **Advanced Filters**: Filter by date, location, people, objects
7. **Albums**: Support for organizing photos into albums
8. **Sharing**: Generate shareable links with permissions
9. **RAG System**: Question-answering over photo collection
10. **Video Support**: Extend to video frame analysis

## References

- [LLaVA Paper](https://arxiv.org/abs/2304.08485)
- [CLIP Paper](https://arxiv.org/abs/2103.00020)
- [Milvus Documentation](https://milvus.io/docs)
- [CLIP GitHub](https://github.com/openai/CLIP)
- [LLaVA GitHub](https://github.com/haotian-liu/LLaVA)

