#!/usr/bin/env python3
"""
LLaVA Server - Image Description Service
Generates natural language descriptions of images using LLaVA model.
"""

import os
import logging
import base64
from io import BytesIO
from typing import Dict, Optional

import torch
from PIL import Image
from flask import Flask, request, jsonify
from transformers import AutoProcessor, LlavaForConditionalGeneration
from transformers.utils import logging as transformers_logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
MODEL_NAME = os.getenv("MODEL_NAME", "llava-hf/llava-1.5-7b-hf")
DEVICE = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
PORT = int(os.getenv("PORT", "8000"))

# Initialize Flask app
app = Flask(__name__)

# Global model and processor
model = None
processor = None


def load_model():
    """Load LLaVA model and processor."""
    global model, processor
    
    try:
        logger.info("="*70)
        logger.info(f"🚀 Loading LLaVA model: {MODEL_NAME}")
        logger.info(f"📱 Using device: {DEVICE}")
        logger.info("="*70)
        
        # Enable transformers progress bars
        transformers_logging.set_verbosity_info()
        transformers_logging.enable_progress_bar()
        
        # Load processor
        logger.info("📥 Downloading/Loading processor...")
        processor = AutoProcessor.from_pretrained(
            MODEL_NAME,
            resume_download=True,
            local_files_only=False
        )
        logger.info("✅ Processor loaded successfully")
        
        # Load model with optimizations
        logger.info("📥 Downloading/Loading model weights (this may take a while for first run)...")
        logger.info("💡 Progress bars will show download status...")
        
        if DEVICE == "cuda":
            model = LlavaForConditionalGeneration.from_pretrained(
                MODEL_NAME,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                device_map="auto",
                resume_download=True,
                local_files_only=False
            )
        else:
            logger.warning("⚠️  Running on CPU - this will be slow!")
            logger.info("💾 Loading model with memory optimization...")
            # Use low_cpu_mem_usage=True even on CPU to reduce memory footprint
            # Load in float16 to reduce memory usage (15GB -> ~7.5GB)
            model = LlavaForConditionalGeneration.from_pretrained(
                MODEL_NAME,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                resume_download=True,
                local_files_only=False
            )
            model = model.to(DEVICE)
        
        logger.info("="*70)
        logger.info("✅ Model loaded successfully!")
        logger.info("🎉 Server is ready to process images")
        logger.info("="*70)
        return True
        
    except Exception as e:
        logger.error("="*70)
        logger.error(f"❌ Failed to load model: {e}")
        logger.error("="*70)
        return False


def generate_description(image: Image.Image, prompt: Optional[str] = None) -> str:
    """
    Generate a description for an image using LLaVA.
    
    Args:
        image: PIL Image object
        prompt: Optional custom prompt (default: describe the image)
    
    Returns:
        Generated description text
    """
    if model is None or processor is None:
        raise RuntimeError("Model not loaded")
    
    # Default prompt for photo description
    if prompt is None:
        prompt = "USER: <image>\nDescribe this image in detail in less than 60 works. What objects, people, actions, and setting do you see?\nASSISTANT:"
    
    try:
        # Prepare inputs
        inputs = processor(text=prompt, images=image, return_tensors="pt")
        
        # Move to device
        if DEVICE == "cuda":
            inputs = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v 
                     for k, v in inputs.items()}
        
        # Generate description
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                num_beams=1
            )
        
        # Decode output
        description = processor.decode(output_ids[0], skip_special_tokens=True)
        
        # Extract the assistant's response
        if "ASSISTANT:" in description:
            description = description.split("ASSISTANT:")[-1].strip()
        
        return description
        
    except Exception as e:
        logger.error(f"Error generating description: {e}")
        raise


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    if model is None or processor is None:
        return jsonify({
            "status": "unhealthy",
            "error": "Model not loaded"
        }), 503
    
    return jsonify({
        "status": "healthy",
        "model": MODEL_NAME,
        "device": DEVICE
    }), 200


@app.route('/describe', methods=['POST'])
def describe_image():
    """
    Describe an image.
    
    Accepts:
        - multipart/form-data with 'image' file
        - JSON with 'image_base64' field
        - JSON with 'image_path' field (for files in /images)
    
    Returns:
        JSON with 'description' field
    """
    try:
        image = None
        
        # Handle multipart file upload
        if 'image' in request.files:
            file = request.files['image']
            image = Image.open(file.stream).convert('RGB')
            logger.info(f"Processing uploaded image: {file.filename}")
        
        # Handle JSON with base64 image
        elif request.is_json:
            data = request.get_json()
            
            if 'image_base64' in data:
                image_data = base64.b64decode(data['image_base64'])
                image = Image.open(BytesIO(image_data)).convert('RGB')
                logger.info("Processing base64 image")
            
            elif 'image_path' in data:
                image_path = data['image_path']
                # Security: ensure path is within /images
                if not image_path.startswith('/images/'):
                    return jsonify({"error": "Invalid image path"}), 400
                
                if not os.path.exists(image_path):
                    return jsonify({"error": "Image not found"}), 404
                
                image = Image.open(image_path).convert('RGB')
                logger.info(f"Processing image from path: {image_path}")
            
            else:
                return jsonify({
                    "error": "Missing image data. Provide 'image_base64' or 'image_path'"
                }), 400
        
        else:
            return jsonify({
                "error": "Invalid request. Send image as multipart/form-data or JSON"
            }), 400
        
        if image is None:
            return jsonify({"error": "Failed to load image"}), 400
        
        # Get custom prompt if provided
        custom_prompt = None
        if request.is_json:
            data = request.get_json()
            custom_prompt = data.get('prompt')
        
        # Generate description
        description = generate_description(image, custom_prompt)
        
        logger.info(f"Generated description: {description[:100]}...")
        
        return jsonify({
            "description": description,
            "model": MODEL_NAME
        }), 200
        
    except Exception as e:
        logger.error(f"Error in describe endpoint: {e}", exc_info=True)
        return jsonify({
            "error": str(e)
        }), 500


@app.route('/batch_describe', methods=['POST'])
def batch_describe():
    """
    Describe multiple images in batch.
    
    Accepts JSON with 'image_paths' array.
    Returns JSON with array of descriptions.
    """
    try:
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json"}), 400
        
        data = request.get_json()
        image_paths = data.get('image_paths', [])
        
        if not image_paths:
            return jsonify({"error": "No image_paths provided"}), 400
        
        results = []
        
        for path in image_paths:
            try:
                # Security check
                if not path.startswith('/images/'):
                    results.append({"path": path, "error": "Invalid path"})
                    continue
                
                if not os.path.exists(path):
                    results.append({"path": path, "error": "File not found"})
                    continue
                
                # Process image
                image = Image.open(path).convert('RGB')
                description = generate_description(image)
                
                results.append({
                    "path": path,
                    "description": description
                })
                
                logger.info(f"Processed {path}")
                
            except Exception as e:
                logger.error(f"Error processing {path}: {e}")
                results.append({
                    "path": path,
                    "error": str(e)
                })
        
        return jsonify({
            "results": results,
            "total": len(image_paths),
            "successful": sum(1 for r in results if 'description' in r)
        }), 200
        
    except Exception as e:
        logger.error(f"Error in batch_describe: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/', methods=['GET'])
def index():
    """Root endpoint with API information."""
    return jsonify({
        "service": "LLaVA Image Description Server",
        "version": "1.0.0",
        "model": MODEL_NAME,
        "device": DEVICE,
        "endpoints": {
            "/health": "GET - Health check",
            "/describe": "POST - Describe a single image",
            "/batch_describe": "POST - Describe multiple images"
        }
    }), 200


def main():
    """Main entry point."""
    logger.info("Starting LLaVA Server...")
    
    # Load model
    if not load_model():
        logger.error("Failed to load model. Exiting.")
        exit(1)
    
    # Start Flask server
    logger.info(f"Starting server on port {PORT}")
    app.run(host='0.0.0.0', port=PORT, debug=False)


if __name__ == '__main__':
    main()

