#!/usr/bin/env python3
"""
Photo Search API
Flask API for searching photos by text or image using CLIP embeddings.
"""

import os
import sys
import sqlite3
import logging
from typing import List, Dict, Tuple
from datetime import datetime

import torch
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from transformers import CLIPProcessor, CLIPModel
from transformers.utils import logging as transformers_logging
from pymilvus import connections, Collection, utility

# Environment configuration
MILVUS_HOST = os.getenv('MILVUS_HOST', 'localhost')
MILVUS_PORT = int(os.getenv('MILVUS_PORT', '19530'))
DB_PATH = os.getenv('DB_PATH', '/data/photos.db')
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
PORT = int(os.getenv('PORT', '8080'))

# CLIP model configuration
CLIP_MODEL_NAME = "openai/clip-vit-large-patch14"
IMAGE_COLLECTION = "image_embeddings"
TEXT_COLLECTION = "text_embeddings"

# Configure logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global models and collections
clip_model = None
clip_processor = None
image_collection = None
text_collection = None


# Request logging middleware
@app.before_request
def log_request():
    """Log incoming request details."""
    logger.info("="*80)
    logger.info(f"📨 Incoming Request: {request.method} {request.path}")
    logger.info(f"   Remote Address: {request.remote_addr}")
    logger.info(f"   User Agent: {request.user_agent}")
    
    # Log query parameters
    if request.args:
        logger.info(f"   Query Params: {dict(request.args)}")
    
    # Log JSON body (for POST/PUT requests)
    if request.is_json:
        try:
            body = request.get_json()
            # Mask sensitive data if any
            safe_body = {k: v if k not in ['password', 'token', 'api_key'] else '***' 
                        for k, v in body.items()}
            logger.info(f"   JSON Body: {safe_body}")
        except Exception as e:
            logger.warning(f"   Could not parse JSON body: {e}")
    
    # Log form data
    elif request.form:
        logger.info(f"   Form Data: {dict(request.form)}")
    
    # Log file uploads
    if request.files:
        files_info = {name: f.filename for name, f in request.files.items()}
        logger.info(f"   Uploaded Files: {files_info}")
    
    logger.info("="*80)


@app.after_request
def log_response(response):
    """Log response details."""
    logger.info(f"📤 Response: {request.method} {request.path} - Status {response.status_code}")
    
    # Log response size
    if response.content_length:
        logger.info(f"   Response Size: {response.content_length} bytes")
    
    return response


def load_clip_model():
    """Load CLIP model and processor."""
    global clip_model, clip_processor
    
    try:
        logger.info("="*70)
        logger.info(f"🚀 Loading CLIP model: {CLIP_MODEL_NAME}")
        logger.info("="*70)
        
        # Enable transformers progress bars
        transformers_logging.set_verbosity_info()
        transformers_logging.enable_progress_bar()
        
        # Load processor
        logger.info("📥 Downloading/Loading CLIP processor...")
        clip_processor = CLIPProcessor.from_pretrained(
            CLIP_MODEL_NAME,
            resume_download=True,
            local_files_only=False
        )
        logger.info("✅ Processor loaded successfully")

        # Load model
        logger.info("📥 Downloading/Loading CLIP model weights...")
        logger.info("💡 Progress bars will show download status...")
        clip_model = CLIPModel.from_pretrained(
            CLIP_MODEL_NAME,
            resume_download=True,
            local_files_only=False
        )
        # Move to GPU if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        clip_model = clip_model.to(device)

        logger.info("="*70)
        logger.info(f"✅ CLIP model loaded successfully on {device}")
        logger.info("🎉 Ready to process images and text")
        logger.info("="*70)        
    except Exception as e:
        logger.error("="*70)
        logger.error(f"❌ Failed to load CLIP model: {e}")
        logger.error("="*70)
        raise


def connect_milvus():
    """Connect to Milvus and load collections."""
    global image_collection, text_collection
    
    logger.info(f"Connecting to Milvus at {MILVUS_HOST}:{MILVUS_PORT}")
    
    connections.connect(
        alias="default",
        host=MILVUS_HOST,
        port=MILVUS_PORT
    )
    
    # Check collections exist
    if not utility.has_collection(IMAGE_COLLECTION):
        raise RuntimeError(f"Collection '{IMAGE_COLLECTION}' not found")
    
    if not utility.has_collection(TEXT_COLLECTION):
        raise RuntimeError(f"Collection '{TEXT_COLLECTION}' not found")
    
    # Load collections
    image_collection = Collection(IMAGE_COLLECTION)
    text_collection = Collection(TEXT_COLLECTION)
    
    image_collection.load()
    text_collection.load()
    
    logger.info("Milvus collections loaded")


def get_db_connection():
    """Get SQLite database connection."""
    return sqlite3.connect(DB_PATH)


def get_image_embedding(image: Image.Image) -> List[float]:
    """Generate CLIP embedding for an image."""
    if clip_model is None or clip_processor is None:
        raise RuntimeError("CLIP model not loaded")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    inputs = clip_processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        image_features = clip_model.get_image_features(**inputs)
        # Normalize
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    
    return image_features.cpu().numpy()[0].tolist()


def get_text_embedding(text: str) -> List[float]:
    """Generate CLIP embedding for text."""
    if clip_model is None or clip_processor is None:
        raise RuntimeError("CLIP model not loaded")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    inputs = clip_processor(text=[text], return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        text_features = clip_model.get_text_features(**inputs)
        # Normalize
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    
    return text_features.cpu().numpy()[0].tolist()


def search_milvus(collection: Collection, embedding: List[float], 
                 limit: int, threshold: float) -> List[Tuple[str, float]]:
    """
    Search Milvus collection for similar embeddings.
    
    Returns list of (photo_id, similarity_score) tuples.
    """
    search_params = {
        "metric_type": "COSINE",
        "params": {"nprobe": 10}
    }
    
    results = collection.search(
        data=[embedding],
        anns_field="embedding",
        param=search_params,
        limit=limit * 2,  # Get more to filter
        output_fields=["photo_id"]
    )
    
    matches = []
    for hits in results:
        for hit in hits:
            similarity = float(hit.distance)
            if similarity >= threshold:
                photo_id = hit.entity.get('photo_id')
                matches.append((photo_id, similarity))
    
    return matches


def get_photo_metadata(photo_ids: List[str]) -> Dict[str, Dict]:
    """Get photo metadata from SQLite."""
    if not photo_ids:
        return {}
    
    conn = get_db_connection()
    cursor = conn.cursor()
    
    placeholders = ','.join('?' * len(photo_ids))
    query = f'''
        SELECT photo_id, file_path, description, created_at, 
               file_size, width, height, exif_data
        FROM photos
        WHERE photo_id IN ({placeholders})
    '''
    
    cursor.execute(query, photo_ids)
    rows = cursor.fetchall()
    conn.close()
    
    metadata = {}
    for row in rows:
        photo_id = row[0]
        metadata[photo_id] = {
            'photo_id': row[0],
            'file_path': row[1],
            'description': row[2],
            'created_at': row[3],
            'file_size': row[4],
            'width': row[5],
            'height': row[6],
            'exif_data': row[7]
        }
    
    return metadata


def merge_search_results(image_results: List[Tuple[str, float]],
                        text_results: List[Tuple[str, float]],
                        limit: int) -> List[Tuple[str, float]]:
    """
    Merge and deduplicate results from both collections.
    Takes the best score for each photo_id.
    """
    scores = {}
    
    for photo_id, score in image_results:
        scores[photo_id] = max(scores.get(photo_id, 0), score)
    
    for photo_id, score in text_results:
        scores[photo_id] = max(scores.get(photo_id, 0), score)
    
    # Sort by score descending
    sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    return sorted_results[:limit]


@app.route('/', methods=['GET'])
def index():
    """Serve the web UI."""
    return '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Photo Search - Find Your Memories</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        
        header {
            text-align: center;
            color: white;
            margin-bottom: 40px;
        }
        
        h1 {
            font-size: 3rem;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
        }
        
        .subtitle {
            font-size: 1.2rem;
            opacity: 0.9;
        }
        
        .search-box {
            background: white;
            border-radius: 20px;
            padding: 30px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            margin-bottom: 30px;
        }
        
        .tabs {
            display: flex;
            gap: 10px;
            margin-bottom: 20px;
        }
        
        .tab {
            flex: 1;
            padding: 15px;
            border: none;
            background: #f3f4f6;
            border-radius: 10px;
            cursor: pointer;
            font-size: 1rem;
            font-weight: 600;
            transition: all 0.3s;
        }
        
        .tab.active {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        
        .tab-content {
            display: none;
        }
        
        .tab-content.active {
            display: block;
        }
        
        input[type="text"],
        input[type="file"] {
            width: 100%;
            padding: 15px;
            border: 2px solid #e5e7eb;
            border-radius: 10px;
            font-size: 1rem;
            margin-bottom: 15px;
            transition: border-color 0.3s;
        }
        
        input[type="text"]:focus,
        input[type="file"]:focus {
            outline: none;
            border-color: #667eea;
        }
        
        button {
            width: 100%;
            padding: 15px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 1.1rem;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        
        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 25px rgba(102, 126, 234, 0.4);
        }
        
        button:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }
        
        .stats-box {
            background: white;
            border-radius: 20px;
            padding: 25px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            margin-bottom: 30px;
        }
        
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
        }
        
        .stat-item {
            text-align: center;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 15px;
        }
        
        .stat-value {
            font-size: 2.5rem;
            font-weight: bold;
            margin-bottom: 5px;
        }
        
        .stat-label {
            font-size: 0.9rem;
            opacity: 0.9;
        }
        
        .results {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
            gap: 20px;
        }
        
        .result-item {
            background: white;
            border-radius: 15px;
            overflow: hidden;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            transition: transform 0.3s;
        }
        
        .result-item:hover {
            transform: translateY(-5px);
        }
        
        .result-image {
            width: 100%;
            height: 200px;
            object-fit: cover;
            background: #f3f4f6;
        }
        
        .result-info {
            padding: 15px;
        }
        
        .result-score {
            display: inline-block;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 5px 12px;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 600;
            margin-bottom: 8px;
        }
        
        .result-filename {
            font-size: 0.9rem;
            color: #6b7280;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            margin-bottom: 10px;
        }
        
        .result-actions {
            display: flex;
            gap: 8px;
            margin-top: 10px;
        }
        
        .location-btn {
            flex: 1;
            padding: 8px 12px;
            background: #f3f4f6;
            color: #374151;
            border: 1px solid #d1d5db;
            border-radius: 8px;
            font-size: 0.85rem;
            font-weight: 500;
            cursor: pointer;
            transition: all 0.2s;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 5px;
        }
        
        .location-btn:hover {
            background: #e5e7eb;
            border-color: #9ca3af;
        }
        
        .location-btn.copied {
            background: #10b981;
            color: white;
            border-color: #10b981;
        }
        
        .loading {
            text-align: center;
            padding: 40px;
            color: white;
        }
        
        .spinner {
            border: 4px solid rgba(255, 255, 255, 0.3);
            border-radius: 50%;
            border-top: 4px solid white;
            width: 50px;
            height: 50px;
            animation: spin 1s linear infinite;
            margin: 0 auto 15px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .no-results {
            text-align: center;
            padding: 60px 20px;
            color: white;
            font-size: 1.2rem;
        }
        
        .error {
            background: #fee2e2;
            color: #991b1b;
            padding: 15px;
            border-radius: 10px;
            margin-top: 15px;
        }
        
        .preview-image {
            max-width: 100%;
            max-height: 300px;
            margin: 15px 0;
            border-radius: 10px;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>📸 Photo Search</h1>
            <p class="subtitle">Find your memories with AI-powered search</p>
        </header>
        
        <div class="stats-box" id="statsBox">
            <div class="stats-grid" id="statsGrid">
                <div class="stat-item">
                    <div class="stat-value">...</div>
                    <div class="stat-label">Loading...</div>
                </div>
            </div>
        </div>
        
        <div class="search-box">
            <div class="tabs">
                <button class="tab active" onclick="switchTab('text')">🔍 Text Search</button>
                <button class="tab" onclick="switchTab('image')">🖼️ Image Search</button>
            </div>
            
            <div id="textTab" class="tab-content active">
                <input type="text" id="textQuery" placeholder="Describe what you're looking for... (e.g., 'sunset on the beach')" onkeypress="handleKeyPress(event, 'text')">
                <button onclick="searchByText()">Search</button>
            </div>
            
            <div id="imageTab" class="tab-content">
                <input type="file" id="imageFile" accept="image/*" onchange="previewImage()">
                <img id="imagePreview" class="preview-image" style="display:none;">
                <button onclick="searchByImage()">Search Similar Images</button>
            </div>
            
            <div id="error" class="error" style="display:none;"></div>
        </div>
        
        <div id="loading" class="loading" style="display:none;">
            <div class="spinner"></div>
            <div>Searching...</div>
        </div>
        
        <div id="results" class="results"></div>
        <div id="noResults" class="no-results" style="display:none;">No results found. Try a different search term!</div>
    </div>
    
    <script>
        let currentTab = 'text';
        
        // Load stats on page load
        loadStats();
        
        function switchTab(tab) {
            currentTab = tab;
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            
            if (tab === 'text') {
                document.querySelectorAll('.tab')[0].classList.add('active');
                document.getElementById('textTab').classList.add('active');
            } else {
                document.querySelectorAll('.tab')[1].classList.add('active');
                document.getElementById('imageTab').classList.add('active');
            }
        }
        
        function handleKeyPress(event, type) {
            if (event.key === 'Enter') {
                if (type === 'text') searchByText();
            }
        }
        
        function previewImage() {
            const file = document.getElementById('imageFile').files[0];
            const preview = document.getElementById('imagePreview');
            
            if (file) {
                const reader = new FileReader();
                reader.onload = function(e) {
                    preview.src = e.target.result;
                    preview.style.display = 'block';
                };
                reader.readAsDataURL(file);
            }
        }
        
        async function loadStats() {
            try {
                const response = await fetch('/stats');
                const data = await response.json();
                
                const statsHtml = `
                    <div class="stat-item">
                        <div class="stat-value">${data.stats.image_collection.total_photos.toLocaleString()}</div>
                        <div class="stat-label">Total Photos</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">${data.stats.text_collection.total_descriptions.toLocaleString()}</div>
                        <div class="stat-label">Descriptions</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value">${(data.stats.database_size_mb).toFixed(1)} MB</div>
                        <div class="stat-label">Database Size</div>
                    </div>
                `;
                document.getElementById('statsGrid').innerHTML = statsHtml;
            } catch (error) {
                console.error('Error loading stats:', error);
            }
        }
        
        async function searchByText() {
            const query = document.getElementById('textQuery').value.trim();
            if (!query) {
                showError('Please enter a search term');
                return;
            }
            
            showLoading();
            hideError();
            
            try {
                const response = await fetch('/search/text', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text: query, limit: 20 })
                });
                
                const data = await response.json();
                displayResults(data.results);
            } catch (error) {
                showError('Search failed: ' + error.message);
            } finally {
                hideLoading();
            }
        }
        
        async function searchByImage() {
            const file = document.getElementById('imageFile').files[0];
            if (!file) {
                showError('Please select an image');
                return;
            }
            
            showLoading();
            hideError();
            
            try {
                const formData = new FormData();
                formData.append('image', file);
                formData.append('limit', '20');
                
                const response = await fetch('/search/image', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                displayResults(data.results);
            } catch (error) {
                showError('Search failed: ' + error.message);
            } finally {
                hideLoading();
            }
        }
        
        function displayResults(results) {
            const resultsDiv = document.getElementById('results');
            const noResults = document.getElementById('noResults');
            
            if (!results || results.length === 0) {
                resultsDiv.innerHTML = '';
                noResults.style.display = 'block';
                return;
            }
            
            noResults.style.display = 'none';
            resultsDiv.innerHTML = results.map((result, index) => {
                // Extract filename from file_path
                const filename = result.file_path ? result.file_path.split('/').pop() : 'Unknown';
                const filePath = result.file_path || 'Path not available';
                return `
                    <div class="result-item">
                        <img src="/images/${result.photo_id}" 
                             alt="${filename}" 
                             class="result-image"
                             onerror="this.src='data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjAwIiBoZWlnaHQ9IjIwMCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48cmVjdCB3aWR0aD0iMjAwIiBoZWlnaHQ9IjIwMCIgZmlsbD0iI2YzZjRmNiIvPjx0ZXh0IHg9IjUwJSIgeT0iNTAlIiBmb250LWZhbWlseT0ic2Fucy1zZXJpZiIgZm9udC1zaXplPSIxNiIgZmlsbD0iIzliYTFhNyIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZHk9Ii4zZW0iPkltYWdlIE5vdCBGb3VuZDwvdGV4dD48L3N2Zz4=';">
                        <div class="result-info">
                            <div class="result-score">Score: ${(result.similarity_score * 100).toFixed(1)}%</div>
                            <div class="result-filename">${filename}</div>
                            <div class="result-actions">
                                <button class="location-btn" onclick="copyFileName('${filename.replace(/'/g, "\\'")}', ${index})" id="name-btn-${index}">
                                    📄 Copy Name
                                </button>
                                <button class="location-btn" onclick="copyFilePath('${filePath.replace(/'/g, "\\'")}', ${index})" id="path-btn-${index}">
                                    📁 Copy Path
                                </button>
                            </div>
                        </div>
                    </div>
                `;
            }).join('');
        }
        
        function copyFileName(fileName, index) {
            const btn = document.getElementById(`name-btn-${index}`);
            
            navigator.clipboard.writeText(fileName).then(() => {
                // Show success feedback
                btn.classList.add('copied');
                btn.textContent = '✓ Copied!';
                
                // Reset after 2 seconds
                setTimeout(() => {
                    btn.classList.remove('copied');
                    btn.textContent = '📄 Copy Name';
                }, 2000);
            }).catch(err => {
                console.error('Failed to copy filename:', err);
                alert('Failed to copy filename to clipboard');
            });
        }
        
        function copyFilePath(filePath, index) {
            const btn = document.getElementById(`path-btn-${index}`);
            
            navigator.clipboard.writeText(filePath).then(() => {
                // Show success feedback
                btn.classList.add('copied');
                btn.textContent = '✓ Copied!';
                
                // Reset after 2 seconds
                setTimeout(() => {
                    btn.classList.remove('copied');
                    btn.textContent = '📁 Copy Path';
                }, 2000);
            }).catch(err => {
                console.error('Failed to copy path:', err);
                alert('Failed to copy path to clipboard');
            });
        }
        
        function showLoading() {
            document.getElementById('loading').style.display = 'block';
            document.getElementById('results').innerHTML = '';
            document.getElementById('noResults').style.display = 'none';
        }
        
        function hideLoading() {
            document.getElementById('loading').style.display = 'none';
        }
        
        function showError(message) {
            const errorDiv = document.getElementById('error');
            errorDiv.textContent = message;
            errorDiv.style.display = 'block';
        }
        
        function hideError() {
            document.getElementById('error').style.display = 'none';
        }
    </script>
</body>
</html>
    '''


@app.route('/api', methods=['GET'])
def api_info():
    """API information endpoint."""
    return jsonify({
        "service": "Photo Search API",
        "version": "1.0.0",
        "endpoints": {
            "/": "GET - Web UI",
            "/api": "GET - API information",
            "/health": "GET - Health check",
            "/stats": "GET - Collection statistics",
            "/search/text": "POST - Search by text description",
            "/search/image": "POST - Search by image upload"
        }
    }), 200


@app.route('/images/<photo_id>', methods=['GET'])
def serve_image(photo_id):
    """Serve image by photo_id (looks up actual file path from database)."""
    try:
        # Remove .jpg extension if present
        if photo_id.endswith('.jpg'):
            photo_id = photo_id[:-4]
        
        # Query database for actual file path
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT file_path FROM photos WHERE photo_id = ?', (photo_id,))
        row = cursor.fetchone()
        conn.close()
        
        if not row:
            logger.error(f"Photo ID {photo_id} not found in database")
            return jsonify({"error": "Image not found"}), 404
        
        file_path = row[0]
        
        # file_path is absolute, so extract directory and filename
        import os
        directory = os.path.dirname(file_path)
        filename = os.path.basename(file_path)
        
        logger.debug(f"Serving {filename} from {directory}")
        return send_from_directory(directory, filename)
        
    except Exception as e:
        logger.error(f"Error serving image {photo_id}: {e}")
        return jsonify({"error": "Image not found"}), 404


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    try:
        # Check Milvus connection
        milvus_status = "connected" if image_collection and text_collection else "disconnected"
        
        # Check database
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM photos")
        photo_count = cursor.fetchone()[0]
        conn.close()
        
        return jsonify({
            "status": "healthy",
            "milvus": milvus_status,
            "database": "connected",
            "total_photos": photo_count
        }), 200
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({
            "status": "unhealthy",
            "error": str(e)
        }), 503


@app.route('/stats', methods=['GET'])
def get_stats():
    """Get collection statistics."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM photos")
        total_photos = cursor.fetchone()[0]
        
        # Get database size
        cursor.execute("SELECT page_count * page_size as size FROM pragma_page_count(), pragma_page_size()")
        db_size_bytes = cursor.fetchone()[0]
        db_size_mb = db_size_bytes / (1024 * 1024)
        
        conn.close()
        
        # Get Milvus stats
        image_count = image_collection.num_entities
        text_count = text_collection.num_entities
        
        return jsonify({
            "stats": {
                "image_collection": {
                    "total_photos": image_count
                },
                "text_collection": {
                    "total_descriptions": text_count
                },
                "database_size_mb": db_size_mb
            },
            "total_photos": total_photos,
            "image_embeddings": image_count,
            "text_embeddings": text_count,
            "collections_healthy": image_count == text_count == total_photos
        }), 200
        
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/search/text', methods=['POST'])
def search_by_text():
    """
    Search photos by text description.
    
    Request body:
        {
            "text": "description to search for",
            "limit": 10,  // optional, default 10
            "threshold": 0.0  // optional, default 0.0
        }
    """
    try:
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json"}), 400
        
        data = request.get_json()
        
        # Validate input
        text = data.get('text')
        if not text:
            return jsonify({"error": "Missing 'text' field"}), 400
        
        limit = data.get('limit', 10)
        threshold = data.get('threshold', 0.0)
        
        # Validate parameters
        if not isinstance(limit, int) or limit < 1 or limit > 100:
            return jsonify({"error": "limit must be between 1 and 100"}), 400
        
        if not isinstance(threshold, (int, float)) or threshold < 0 or threshold > 1:
            return jsonify({"error": "threshold must be between 0 and 1"}), 400
        
        logger.info(f"Text search: '{text}' (limit={limit}, threshold={threshold})")
        
        # Generate text embedding
        text_embedding = get_text_embedding(text)
        
        # Search both collections
        image_results = search_milvus(image_collection, text_embedding, limit, threshold)
        text_results = search_milvus(text_collection, text_embedding, limit, threshold)
        logger.info(f"image_results: {image_results}")
        logger.info(f"text_results: {text_results}")
        
        # Merge results
        merged_results = merge_search_results(image_results, text_results, limit)
        logger.info(f"merged_results: {merged_results}")
        # Get metadata
        photo_ids = [photo_id for photo_id, _ in image_results]
        metadata = get_photo_metadata(photo_ids)
        
        # Build response
        results = []
        for photo_id, score in image_results:
            if photo_id in metadata:
                result = metadata[photo_id].copy()
                result['similarity_score'] = round(score, 4)
                results.append(result)
        
        logger.info(f"Found {len(results)} results")
        logger.info(f"results: {results}")
        
        return jsonify({
            "results": results,
            "query": text,
            "total_results": len(results),
            "limit": limit,
            "threshold": threshold
        }), 200
        
    except Exception as e:
        logger.error(f"Error in text search: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/search/image', methods=['POST'])
def search_by_image():
    """
    Search photos by uploaded image.
    
    Accepts multipart/form-data with:
        - image: Image file
        - limit: (optional) Number of results, default 10
        - threshold: (optional) Similarity threshold, default 0.0
    """
    try:
        # Check if image was uploaded
        if 'image' not in request.files:
            return jsonify({"error": "No image file provided"}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({"error": "Empty filename"}), 400
        
        # Get parameters
        limit = int(request.form.get('limit', 10))
        threshold = float(request.form.get('threshold', 0.0))
        
        # Validate parameters
        if limit < 1 or limit > 100:
            return jsonify({"error": "limit must be between 1 and 100"}), 400
        
        if threshold < 0 or threshold > 1:
            return jsonify({"error": "threshold must be between 0 and 1"}), 400
        
        logger.info(f"Image search: {file.filename} (limit={limit}, threshold={threshold})")
        
        # Load and process image
        image = Image.open(file.stream).convert('RGB')
        
        # Generate image embedding
        image_embedding = get_image_embedding(image)
        
        # Search both collections
        image_results = search_milvus(image_collection, image_embedding, limit, threshold)
        text_results = search_milvus(text_collection, image_embedding, limit, threshold)
        
        # Merge results
        merged_results = merge_search_results(image_results, text_results, limit)
        
        # Get metadata
        photo_ids = [photo_id for photo_id, _ in merged_results]
        metadata = get_photo_metadata(photo_ids)
        
        # Build response
        results = []
        for photo_id, score in merged_results:
            if photo_id in metadata:
                result = metadata[photo_id].copy()
                result['similarity_score'] = round(score, 4)
                results.append(result)
        
        logger.info(f"Found {len(results)} results")
        
        return jsonify({
            "results": results,
            "query_image": file.filename,
            "total_results": len(results),
            "limit": limit,
            "threshold": threshold
        }), 200
        
    except Exception as e:
        logger.error(f"Error in image search: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/search/similar/<photo_id>', methods=['GET'])
def search_similar(photo_id: str):
    """
    Find similar photos to a specific photo by ID.
    
    Query parameters:
        - limit: Number of results (default 10)
        - threshold: Similarity threshold (default 0.0)
    """
    try:
        limit = int(request.args.get('limit', 10))
        threshold = float(request.args.get('threshold', 0.0))
        
        logger.info(f"Similar search for photo_id: {photo_id}")
        
        # Get photo from database
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT file_path FROM photos WHERE photo_id = ?",
            (photo_id,)
        )
        row = cursor.fetchone()
        conn.close()
        
        if not row:
            return jsonify({"error": "Photo not found"}), 404
        
        file_path = row[0]
        
        if not os.path.exists(file_path):
            return jsonify({"error": "Image file not found"}), 404
        
        # Load image and generate embedding
        image = Image.open(file_path).convert('RGB')
        image_embedding = get_image_embedding(image)
        
        # Search collections
        image_results = search_milvus(image_collection, image_embedding, limit + 1, threshold)
        text_results = search_milvus(text_collection, image_embedding, limit + 1, threshold)
        print("text_results", text_results)
        # import pdb; pdb.set_trace()
        
        # Merge and filter out the query photo itself
        merged_results = merge_search_results(image_results, text_results, limit + 1)
        merged_results = [(pid, score) for pid, score in merged_results if pid != photo_id]
        merged_results = merged_results[:limit]
        print("merged_results", merged_results)
        
        # Get metadata
        photo_ids = [photo_id for photo_id, _ in merged_results]
        metadata = get_photo_metadata(photo_ids)
        
        # Build response
        results = []
        for pid, score in merged_results:
            if pid in metadata:
                result = metadata[pid].copy()
                result['similarity_score'] = round(score, 4)
                results.append(result)
        
        logger.info(f"Found {len(results)} similar photos")
        
        return jsonify({
            "results": results,
            "query_photo_id": photo_id,
            "total_results": len(results)
        }), 200
        
    except Exception as e:
        logger.error(f"Error in similar search: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


def initialize():
    """Initialize the application."""
    logger.info("=== Photo Search API Starting ===")
    logger.info(f"Milvus: {MILVUS_HOST}:{MILVUS_PORT}")
    logger.info(f"Database: {DB_PATH}")
    
    # Load CLIP model
    load_clip_model()
    
    # Connect to Milvus
    connect_milvus()
    
    logger.info("Initialization complete")


def main():
    """Main entry point."""
    try:
        initialize()
        
        logger.info(f"Starting Flask server on port {PORT}")
        app.run(host='0.0.0.0', port=PORT, debug=False)
        
    except Exception as e:
        logger.error(f"Failed to start server: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()

