#!/bin/bash
# Stop Photo-Lens services

echo "=== Stopping Photo-Lens ==="
docker-compose down

echo ""
echo "✅ All services stopped"
echo ""
echo "To remove all data, run: docker-compose down -v"

