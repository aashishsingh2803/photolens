#!/bin/bash
# Test the Photo Search API

set -e

API_URL="http://localhost:8080"

echo "=== Testing Photo Search API ==="
echo ""

# Test health endpoint
echo "1. Testing health endpoint..."
curl -s "${API_URL}/health" | python3 -m json.tool
echo ""
echo ""

# Test stats endpoint
echo "2. Testing stats endpoint..."
curl -s "${API_URL}/stats" | python3 -m json.tool
echo ""
echo ""

# Test text search
echo "3. Testing text search..."
curl -s -X POST "${API_URL}/search/text" \
  -H "Content-Type: application/json" \
  -d '{"text": "sunset", "limit": 5}' | python3 -m json.tool
echo ""
echo ""

echo "=== API Test Complete ==="
echo ""
echo "For image search, use:"
echo "curl -X POST ${API_URL}/search/image -F 'image=@/path/to/image.jpg' -F 'limit=5'"

