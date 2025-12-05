# 📸 Photo-Lens: AI-Powered Photo Intelligence System

A fully local, AI-powered photo intelligence system that automatically describes, embeds, and searches your photos using state-of-the-art models.

## 🌟 Features

- **Automatic Photo Description**: Uses LLaVA (Large Language and Vision Assistant) to generate natural language descriptions of your photos
- **Advanced Embedding**: Leverages CLIP (openai/clip-vit-large-patch14) for powerful semantic embeddings
- **Vector Search**: Stores embeddings in Milvus for lightning-fast similarity search
- **Beautiful Web UI**: Modern, responsive web interface with:
  - 🔍 Text-based search: Find photos using natural language queries
  - 🖼️ Image-based search: Find similar photos by uploading an image
  - 📁 **File Location Help**: Get instructions and commands to open photos in Finder/Explorer
  - 📋 **Copy Path**: One-click copy of file paths to clipboard
  - 👁️ **Show/Hide Path**: Toggle display of full file paths
- **Real-time Monitoring**: Automatically watches directories for new/deleted photos
- **Local & Private**: Everything runs locally via Docker - no cloud services needed

## 🏗️ Architecture

```
┌─────────────────┐
│  llava-server   │ ← Generates photo descriptions
│  (Port 8000)    │
└─────────────────┘
         ↓
┌─────────────────┐      ┌─────────────────┐
│ photo-watcher   │ ←──→ │ Milvus (Vector) │
│ (Background)    │      │ (Port 19530)    │
└─────────────────┘      └─────────────────┘
         ↓                        ↑
┌─────────────────┐               │
│ SQLite (Meta)   │               │
└─────────────────┘               │
                                  │
                          ┌───────┴────────┐
                          │ photo-search   │
                          │  -api (8080)   │
                          └────────────────┘
```

## 📋 Prerequisites

- Docker & Docker Compose
- NVIDIA GPU with CUDA support (for LLaVA model)
- At least 16GB RAM recommended
- ~20GB free disk space for models

## 🚀 Quick Start

### 1. Clone and Setup

```bash
git clone <your-repo>
cd Photo-lens

# Create directories
mkdir -p images data volumes/{etcd,minio,milvus}

# Configure environment (optional)
cp .env.example .env
# Edit .env to customize paths, models, etc.
```

### 2. Download Models (Recommended)

Pre-download models to avoid long wait times on first startup:

```bash
# Option 1: Using Python (if you have Python 3.10+)
pip install torch transformers pillow
python download-models.py

# Option 2: Using Docker (no Python install needed)
bash download-models.sh
```

This downloads ~15GB once and caches it locally. Skip this step if you want models to download during container startup (slower).

### 3. Add Photos

```bash
# Copy your photos to the images directory
cp ~/Pictures/*.jpg ./images/
```

### 4. Start Services

```bash
# Build and start all services
docker-compose up -d

# Watch logs (optional)
docker-compose logs -f
```

**First startup**:
- If you pre-downloaded models: ~2-5 minutes (models load from cache)
- If not pre-downloaded: ~15-20 minutes (downloads ~15GB of models)

### 5. Check Status

```bash
# Check all services are healthy
docker-compose ps

# View photo-watcher logs
docker-compose logs photo-watcher

# View search API logs
docker-compose logs photo-search-api
```

## 🔍 Using the Search

### Web UI (Recommended)

Open your browser and navigate to:
```
http://localhost:8080
```

The web interface provides:
1. **Text Search Tab**: Type what you're looking for (e.g., "sunset on the beach", "family gathering")
2. **Image Search Tab**: Upload a photo to find similar images
3. **Result Actions**: For each photo result, you can:
   - **📁 Show Instructions** - Get instructions to open the photo in Finder/Explorer
   - **👁️ Show Path** - Displays the full file path
   - **📋 Copy Path** - Copies the file path to clipboard

#### About "Show Instructions" Feature

**Docker Limitation:** Due to Docker containerization, the app cannot directly open Finder/Explorer on your host machine. Instead, clicking the button will:

1. Show you a helpful dialog with step-by-step instructions
2. Provide a Terminal command you can copy and paste
3. Offer alternative methods to navigate to your file

**Quick Workflow:**
1. Click **"📋 Copy Path"** to copy the file path
2. Open Finder
3. Press `Cmd+Shift+G` (macOS) or `Ctrl+L` (Windows)
4. Paste the path and press Enter

**Or use Terminal:**
1. Click **"📁 Show Instructions"**
2. Click OK to copy the command
3. Open Terminal and paste the command

This approach works on all platforms:
- **macOS**: Terminal command opens Finder and highlights the file
- **Windows**: Command opens Explorer and selects the file  
- **Linux**: Opens your default file manager

### API Usage

### Text-Based Search

Find photos using natural language descriptions:

```bash
curl -X POST http://localhost:8080/search/text \
  -H "Content-Type: application/json" \
  -d '{
    "text": "a dog playing in the park",
    "limit": 10
  }'
```

Response:
```json
{
  "results": [
    {
      "photo_id": "abc123",
      "path": "/images/dog_park_2024.jpg",
      "description": "A golden retriever playing fetch in a sunny park",
      "similarity_score": 0.92,
      "timestamp": "2024-11-01T10:30:00"
    }
  ],
  "query": "a dog playing in the park",
  "total_results": 5
}
```

### Image-Based Search

Find similar photos by uploading an image:

```bash
curl -X POST http://localhost:8080/search/image \
  -F "image=@/path/to/your/photo.jpg" \
  -F "limit=10"
```

### Health Check

```bash
curl http://localhost:8080/health
```

## ⚙️ Configuration

Edit `.env` file to customize:

```bash
# Directories
IMAGES_DIR=./images              # Where your photos are stored
WATCH_DIRS=/images               # Directories to monitor (comma-separated)
DB_DIR=./data                    # SQLite database location

# Path mapping for "Open in Finder" feature
# Set this to the absolute path where your images are located on your host machine
# Example: /Users/yourusername/Photos or /Users/aashish.singh/Self/Photo-lens/images
HOST_IMAGE_PATH=$(pwd)/images    # Automatically uses current directory + /images

# Photo Watcher
POLL_INTERVAL=60                 # Check for new photos every N seconds

# Models
LLAVA_MODEL=liuhaotian/llava-v1.5-7b-hf  # LLaVA model to use
DEVICE=cuda                      # cuda or cpu

# Logging
LOG_LEVEL=INFO                   # DEBUG, INFO, WARNING, ERROR
```

### Multiple Watch Directories

To watch multiple directories:

```bash
WATCH_DIRS=/images,/photos,/family-albums
```

Make sure to mount them in docker-compose.yml:

```yaml
photo-watcher:
  volumes:
    - ./images:/images
    - ./photos:/photos
    - ./family-albums:/family-albums
```

## 📊 API Reference

### POST /search/text

Search photos using text description.

**Request Body:**
```json
{
  "text": "string (required)",
  "limit": "integer (optional, default: 10)",
  "threshold": "float (optional, default: 0.0)"
}
```

**Response:** List of matching photos with metadata

### POST /search/image

Search photos using an uploaded image.

**Request:** multipart/form-data
- `image`: Image file
- `limit`: Integer (optional, default: 10)
- `threshold`: Float (optional, default: 0.0)

**Response:** List of similar photos with metadata

### GET /health

Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "milvus": "connected",
  "database": "connected"
}
```

### GET /stats

Get statistics about indexed photos.

**Response:**
```json
{
  "total_photos": 1234,
  "image_embeddings": 1234,
  "text_embeddings": 1234,
  "collections_healthy": true
}
```

### POST /open-location/:photo_id

Open the file location in the system file manager (Finder/Explorer) and highlight the photo.

**Path Parameter:**
- `photo_id`: The unique identifier of the photo

**Response:**
```json
{
  "success": true,
  "message": "File location opened successfully",
  "file_path": "/path/to/photo.jpg"
}
```

**Note:** Requires `HOST_IMAGE_PATH` environment variable to be set for proper path mapping from container to host.

## 🔧 Troubleshooting

### Service won't start

```bash
# Check logs
docker-compose logs <service-name>

# Restart specific service
docker-compose restart <service-name>

# Rebuild if needed
docker-compose build --no-cache <service-name>
docker-compose up -d <service-name>
```

### CUDA/GPU Issues

If you don't have a GPU, modify `llava-server` in docker-compose.yml:

```yaml
llava-server:
  environment:
    - DEVICE=cpu
  # Remove the deploy section with GPU requirements
```

Note: CPU mode will be significantly slower.

### Milvus Connection Issues

```bash
# Check Milvus is healthy
docker-compose ps milvus

# Restart Milvus stack
docker-compose restart etcd minio milvus
```

### Photos Not Being Processed

```bash
# Check watcher logs
docker-compose logs photo-watcher

# Verify permissions
ls -la ./images

# Manually trigger by touching a file
touch ./images/test.jpg
```

### File Path Issues

If file paths shown are incorrect:

1. **Check HOST_IMAGE_PATH is set correctly**:
   ```bash
   # View current environment variable
   docker-compose exec photo-search-api env | grep HOST_IMAGE_PATH
   
   # Should show the absolute path to your images directory on the host
   ```

2. **Set the correct path in your .env file**:
   ```bash
   # Use absolute path to your images directory
   HOST_IMAGE_PATH=/Users/yourusername/Self/Photo-lens/images
   ```

3. **Restart the service after changing .env**:
   ```bash
   docker-compose restart photo-search-api
   ```

**Note**: Due to Docker limitations, the app provides instructions to open files rather than opening them directly. This is a technical limitation of running inside containers.

## 🗄️ Database Schema

### SQLite (photos.db)

```sql
photos (
  photo_id TEXT PRIMARY KEY,
  file_path TEXT UNIQUE,
  description TEXT,
  created_at TIMESTAMP,
  updated_at TIMESTAMP,
  file_size INTEGER,
  width INTEGER,
  height INTEGER,
  exif_data TEXT,
  image_embedding_id TEXT,
  text_embedding_id TEXT
)
```

### Milvus Collections

- **image_embeddings**: 768-dimensional CLIP image embeddings
- **text_embeddings**: 768-dimensional CLIP text embeddings

## 🧹 Maintenance

### Clean Up

```bash
# Stop all services
docker-compose down

# Remove volumes (WARNING: deletes all data)
docker-compose down -v
rm -rf volumes/ data/

# Remove images
docker-compose down --rmi all
```

### Backup

```bash
# Backup database
cp data/photos.db data/photos.db.backup

# Backup Milvus data
tar -czf milvus-backup.tar.gz volumes/milvus/
```

## 📈 Performance Tips

1. **GPU Memory**: LLaVA-7B needs ~8GB VRAM. For larger models (13B), you need 16GB+
2. **Batch Processing**: Initial indexing of large photo libraries can take hours
3. **SSD Storage**: Use SSD for Milvus data directory for better performance
4. **RAM**: Allocate at least 8GB to Docker
5. **Search Speed**: Text embeddings are faster to compute than LLaVA descriptions

## 🛠️ Development

### Project Structure

```
Photo-lens/
├── llava-server/          # LLaVA description service
│   ├── Dockerfile
│   ├── main.py
│   └── requirements.txt
├── photo-watcher/         # Directory monitoring service
│   ├── Dockerfile
│   ├── main.py
│   ├── requirements.txt
│   └── config.yaml
├── photo-search-api/      # Flask search API
│   ├── Dockerfile
│   ├── app.py
│   └── requirements.txt
├── docker-compose.yml     # Orchestration
├── .env                   # Configuration
└── README.md
```

### Local Development

```bash
# Run individual service
cd llava-server
pip install -r requirements.txt
python main.py

# Run with auto-reload
FLASK_ENV=development docker-compose up photo-search-api
```

## 📝 License

MIT License - feel free to use this for personal or commercial projects.

## 🤝 Contributing

Contributions welcome! Please feel free to submit a Pull Request.

## 🙏 Acknowledgments

- [LLaVA](https://github.com/haotian-liu/LLaVA) - Visual instruction tuning
- [CLIP](https://github.com/openai/CLIP) - Contrastive Language-Image Pre-training
- [Milvus](https://milvus.io/) - Vector database
- [Hugging Face](https://huggingface.co/) - Model hosting and transformers library

---

**Note**: This system processes photos locally and doesn't send any data to external services. All AI inference happens on your hardware.

