#!/bin/bash
# Setup script for Photo-Lens

set -e

echo "=== Photo-Lens Setup ==="
echo ""

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed. Please install Docker first."
    exit 1
fi

# Check if Docker Compose is installed
if ! command -v docker-compose &> /dev/null && ! docker compose version &> /dev/null 2>&1; then
    echo "❌ Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

echo "✅ Docker and Docker Compose are installed"
echo ""

# Create necessary directories
echo "Creating directories..."
mkdir -p images
mkdir -p data
mkdir -p volumes/etcd
mkdir -p volumes/minio
mkdir -p volumes/milvus

echo "✅ Directories created"
echo ""

# Get absolute path for HOST_IMAGE_PATH
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
ABSOLUTE_IMAGES_PATH="${SCRIPT_DIR}/images"

# Detect host OS
if [[ "$OSTYPE" == "darwin"* ]]; then
    DETECTED_OS="darwin"
    OS_NAME="macOS"
elif [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" || "$OSTYPE" == "win32" ]]; then
    DETECTED_OS="windows"
    OS_NAME="Windows"
else
    DETECTED_OS="linux"
    OS_NAME="Linux"
fi

# Check for .env file
if [ ! -f .env ]; then
    echo "⚠️  No .env file found. Creating from defaults..."
    cat > .env << EOF
# Directory Configuration
IMAGES_DIR=./images
DB_DIR=./data
DOCKER_VOLUME_DIRECTORY=.

# Path mapping for "Open in Finder" feature
# This should be the absolute path to your images directory on the host
HOST_IMAGE_PATH=${ABSOLUTE_IMAGES_PATH}

# Host OS (detected: ${OS_NAME})
# Values: darwin (macOS), windows, linux
HOST_OS=${DETECTED_OS}

# Watch Configuration
WATCH_DIRS=/images
POLL_INTERVAL=60

# Model Configuration
LLAVA_MODEL=liuhaotian/llava-v1.5-7b-hf
DEVICE=cuda

# Application Configuration
FLASK_ENV=production
LOG_LEVEL=INFO
EOF
    echo "✅ Created .env file with HOST_IMAGE_PATH=${ABSOLUTE_IMAGES_PATH} and HOST_OS=${DETECTED_OS}"
else
    echo "✅ .env file already exists"
    # Check if HOST_IMAGE_PATH is set
    if ! grep -q "HOST_IMAGE_PATH" .env; then
        echo "⚠️  Adding HOST_IMAGE_PATH to existing .env file..."
        echo "" >> .env
        echo "# Path mapping for \"Open in Finder\" feature" >> .env
        echo "HOST_IMAGE_PATH=${ABSOLUTE_IMAGES_PATH}" >> .env
        echo "✅ Added HOST_IMAGE_PATH=${ABSOLUTE_IMAGES_PATH}"
    fi
    # Check if HOST_OS is set
    if ! grep -q "HOST_OS" .env; then
        echo "⚠️  Adding HOST_OS to existing .env file..."
        echo "" >> .env
        echo "# Host OS (detected: ${OS_NAME})" >> .env
        echo "HOST_OS=${DETECTED_OS}" >> .env
        echo "✅ Added HOST_OS=${DETECTED_OS}"
    fi
fi
echo ""

# Check for CUDA support
if command -v nvidia-smi &> /dev/null; then
    echo "✅ NVIDIA GPU detected"
    nvidia-smi --query-gpu=name --format=csv,noheader
else
    echo "⚠️  No NVIDIA GPU detected. LLaVA will run on CPU (slow!)"
    echo "   To use CPU, update docker-compose.yml to remove GPU requirements"
fi
echo ""

echo "=== Setup Complete ==="
echo ""
echo "Next steps:"
echo "1. Copy your photos to ./images/"
echo "2. Run: docker-compose up -d"
echo "3. Monitor logs: docker-compose logs -f"
echo "4. Open web UI: http://localhost:8080"
echo ""
echo "Web UI Features:"
echo "  • Search photos by text or image"
echo "  • Get instructions to open photos in Finder/Explorer"
echo "  • Copy file paths to clipboard"
echo "  • View and toggle full file paths"
echo ""
echo "The first startup will take 10-15 minutes to download models."

