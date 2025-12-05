# Photo-Lens Quick Start Guide

Get up and running with Photo-Lens in under 5 minutes!

## Prerequisites

- Docker & Docker Compose installed
- NVIDIA GPU with CUDA support (optional but recommended)
- At least 16GB RAM
- ~20GB free disk space

## Installation

### 1. Clone and Setup

```bash
git clone <your-repo>
cd Photo-lens

# Run setup script
bash setup.sh
```

Or manually:

```bash
# Create directories
mkdir -p images data volumes/{etcd,minio,milvus}

# Copy environment file
cp .env.example .env
```

### 2. Add Your Photos

```bash
# Copy photos to the images directory
cp ~/Pictures/*.jpg ./images/

# Or create a symlink
ln -s ~/Pictures ./images/my-pictures
```

### 3. Start Services

```bash
# Using the start script
bash start.sh

# Or directly with docker-compose
docker-compose up -d
```

**First startup takes 10-15 minutes** to download:
- LLaVA model (~7-13GB depending on configuration)
- CLIP model (~1GB)
- Milvus and dependencies

### 4. Monitor Progress

```bash
# Watch all logs
docker-compose logs -f

# Watch specific service
docker-compose logs -f photo-watcher

# Check status
docker-compose ps
```

Wait until you see:
```
photo-watcher    | INFO - Processing new image: /images/photo1.jpg
photo-watcher    | INFO - Successfully processed: /images/photo1.jpg
```

## Using the Search API

### Health Check

```bash
curl http://localhost:8080/health
```

### Search by Text

```bash
curl -X POST http://localhost:8080/search/text \
  -H "Content-Type: application/json" \
  -d '{
    "text": "a dog playing in the park",
    "limit": 10
  }'
```

### Search by Image

```bash
curl -X POST http://localhost:8080/search/image \
  -F "image=@/path/to/photo.jpg" \
  -F "limit=10"
```

### Get Statistics

```bash
curl http://localhost:8080/stats
```

## Example Searches

Try these natural language queries:

- "sunset over water"
- "people smiling at a party"
- "red car on a street"
- "food on a table"
- "mountains and trees"
- "birthday cake with candles"

## Management Commands

If you have `make` installed:

```bash
make setup      # Initial setup
make start      # Start services
make stop       # Stop services
make restart    # Restart services
make logs       # View logs
make status     # Check status
make test       # Test API
make clean      # Remove all data (WARNING!)
```

## Troubleshooting

### Services won't start

```bash
# Check logs
docker-compose logs

# Restart specific service
docker-compose restart <service-name>
```

### Out of memory

Edit `.env` and use the smaller model:
```bash
LLAVA_MODEL=liuhaotian/llava-v1.5-7b-hf
```

### No GPU

Edit `.env`:
```bash
DEVICE=cpu
```

And comment out the GPU section in `docker-compose.yml`:
```yaml
llava-server:
  # ...
  # deploy:
  #   resources:
  #     reservations:
  #       devices:
  #         - driver: nvidia
  #           count: 1
  #           capabilities: [gpu]
```

### Photos not being processed

```bash
# Check watcher logs
docker-compose logs photo-watcher

# Verify image directory is mounted
docker-compose exec photo-watcher ls -la /images

# Manually trigger by touching a file
touch ./images/test.jpg
```

### Milvus connection issues

```bash
# Restart Milvus stack
docker-compose restart etcd minio milvus

# Wait 30 seconds, then restart dependent services
docker-compose restart photo-watcher photo-search-api
```

## Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Configure multiple watch directories in `.env`
- Adjust `POLL_INTERVAL` for faster/slower monitoring
- Check out the API documentation in README.md

## Stopping Services

```bash
# Stop all services
docker-compose down

# Stop and remove all data (WARNING!)
docker-compose down -v
rm -rf volumes/ data/
```

## Need Help?

- Check logs: `docker-compose logs -f`
- View service status: `docker-compose ps`
- Read full documentation in [README.md](README.md)
- Check API health: `curl http://localhost:8080/health`

