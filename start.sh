#!/bin/bash
# Start Photo-Lens services

set -e

echo "=== Starting Photo-Lens ==="
echo ""

# Run setup first
if [ -f setup.sh ]; then
    bash setup.sh
fi

echo "Building and starting services..."
docker-compose up -d --build

echo ""
echo "✅ Services are starting..."
echo ""
echo "Monitor startup with: docker-compose logs -f"
echo ""
echo "Services:"
echo "  - LLaVA Server:    http://localhost:8000"
echo "  - Milvus:          localhost:19530"
echo "  - Search API:      http://localhost:8080"
echo ""
echo "Check status with: docker-compose ps"

