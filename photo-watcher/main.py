#!/usr/bin/env python3
"""
Photo Watcher Service
Monitors directories for new/deleted images, generates descriptions and embeddings,
and stores them in Milvus and SQLite.
"""

import os
import sys
import time
import sqlite3
import hashlib
import logging
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Set, Optional, Tuple
from io import BytesIO

import yaml
import requests
import torch
from PIL import Image
from PIL.ExifTags import TAGS
from transformers import CLIPProcessor, CLIPModel
from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility
)

# Load configuration
with open('config.yaml', 'r') as f:
    CONFIG = yaml.safe_load(f)

# Environment configuration
MILVUS_HOST = os.getenv('MILVUS_HOST', 'localhost')
MILVUS_PORT = int(os.getenv('MILVUS_PORT', '19530'))
LLAVA_HOST = os.getenv('LLAVA_HOST', 'localhost')
LLAVA_PORT = int(os.getenv('LLAVA_PORT', '8000'))
WATCH_DIRS = os.getenv('WATCH_DIRS', '/images').split(',')
POLL_INTERVAL = int(os.getenv('POLL_INTERVAL', '60'))
DB_PATH = os.getenv('DB_PATH', '/data/photos.db')
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')

# Configure logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format=CONFIG['log_format']
)
logger = logging.getLogger(__name__)

# Global models
clip_model = None
clip_processor = None


class DatabaseManager:
    """Manages SQLite database operations."""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database schema."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS photos (
                photo_id TEXT PRIMARY KEY,
                file_path TEXT UNIQUE NOT NULL,
                description TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                file_size INTEGER,
                width INTEGER,
                height INTEGER,
                exif_data TEXT,
                image_embedding_id TEXT,
                text_embedding_id TEXT,
                file_hash TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_file_path ON photos(file_path)
        ''')
        
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_photo_id ON photos(photo_id)
        ''')
        
        conn.commit()
        conn.close()
        logger.info(f"Database initialized at {self.db_path}")
    
    def get_connection(self):
        """Get database connection."""
        return sqlite3.connect(self.db_path)
    
    def get_all_photo_paths(self) -> Set[str]:
        """Get all photo paths from database."""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT file_path FROM photos')
        paths = {row[0] for row in cursor.fetchall()}
        conn.close()
        return paths
    
    def get_photo_by_path(self, file_path: str) -> Optional[Dict]:
        """Get photo record by file path."""
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM photos WHERE file_path = ?', (file_path,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            columns = ['photo_id', 'file_path', 'description', 'created_at', 
                      'updated_at', 'file_size', 'width', 'height', 'exif_data',
                      'image_embedding_id', 'text_embedding_id', 'file_hash']
            return dict(zip(columns, row))
        return None
    
    def insert_photo(self, photo_data: Dict):
        """Insert new photo record."""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO photos (
                photo_id, file_path, description, file_size, width, height,
                exif_data, image_embedding_id, text_embedding_id, file_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            photo_data['photo_id'],
            photo_data['file_path'],
            photo_data.get('description'),
            photo_data.get('file_size'),
            photo_data.get('width'),
            photo_data.get('height'),
            photo_data.get('exif_data'),
            photo_data.get('image_embedding_id'),
            photo_data.get('text_embedding_id'),
            photo_data.get('file_hash')
        ))
        
        conn.commit()
        conn.close()
        logger.info(f"Inserted photo: {photo_data['file_path']}")
    
    def delete_photo(self, file_path: str) -> Optional[Dict]:
        """Delete photo record and return its data."""
        photo = self.get_photo_by_path(file_path)
        if photo:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute('DELETE FROM photos WHERE file_path = ?', (file_path,))
            conn.commit()
            conn.close()
            logger.info(f"Deleted photo from DB: {file_path}")
        return photo


class MilvusManager:
    """Manages Milvus vector database operations."""
    
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.connect()
        self.init_collections()
    
    def connect(self):
        """Connect to Milvus."""
        max_retries = CONFIG['max_retries']
        retry_delay = CONFIG['retry_delay']
        
        for attempt in range(max_retries):
            try:
                connections.connect(
                    alias="default",
                    host=self.host,
                    port=self.port
                )
                logger.info(f"Connected to Milvus at {self.host}:{self.port}")
                return
            except Exception as e:
                logger.warning(f"Milvus connection attempt {attempt + 1} failed: {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                else:
                    raise
    
    def init_collections(self):
        """Initialize Milvus collections."""
        for coll_name, coll_config in CONFIG['collections'].items():
            if not utility.has_collection(coll_config['name']):
                self._create_collection(coll_config)
            else:
                logger.info(f"Collection '{coll_config['name']}' already exists")
        
        # Load collections
        self.image_collection = Collection(CONFIG['collections']['image_embeddings']['name'])
        self.text_collection = Collection(CONFIG['collections']['text_embeddings']['name'])
        
        # Load collections into memory
        self.image_collection.load()
        self.text_collection.load()
        logger.info("Collections loaded into memory")
    
    def _create_collection(self, config: Dict):
        """Create a new collection."""
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
            FieldSchema(name="photo_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=config['dimension'])
        ]
        
        schema = CollectionSchema(fields=fields, description=f"{config['name']} collection")
        collection = Collection(name=config['name'], schema=schema)
        
        # Create index
        index_params = {
            "metric_type": config['metric_type'],
            "index_type": config['index_type'],
            "params": {"nlist": config['nlist']}
        }
        collection.create_index(field_name="embedding", index_params=index_params)
        
        logger.info(f"Created collection: {config['name']}")
    
    def insert_embedding(self, collection_name: str, embedding_id: str, 
                        photo_id: str, embedding: List[float]):
        """Insert embedding into collection."""
        collection = Collection(collection_name)
        
        data = [
            [embedding_id],
            [photo_id],
            [embedding]
        ]
        
        collection.insert(data)
        collection.flush()
        logger.debug(f"Inserted embedding {embedding_id} into {collection_name}")
    
    def delete_by_photo_id(self, collection_name: str, photo_id: str):
        """Delete embeddings by photo_id."""
        try:
            collection = Collection(collection_name)
            expr = f'photo_id == "{photo_id}"'
            collection.delete(expr)
            collection.flush()
            logger.debug(f"Deleted embeddings for {photo_id} from {collection_name}")
        except Exception as e:
            logger.error(f"Error deleting from {collection_name}: {e}")


def load_clip_model():
    """Load CLIP model and processor."""
    global clip_model, clip_processor
    
    model_name = CONFIG['clip_model']
    logger.info(f"Loading CLIP model: {model_name}")
    
    clip_processor = CLIPProcessor.from_pretrained(model_name)
    clip_model = CLIPModel.from_pretrained(model_name)
    
    # Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model = clip_model.to(device)
    
    logger.info(f"CLIP model loaded on {device}")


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


def get_image_description(image_path: str) -> Optional[str]:
    """Get image description from LLaVA server."""
    url = f"http://{LLAVA_HOST}:{LLAVA_PORT}/describe"
    
    try:
        data = {"image_path": image_path}
        response = requests.post(url, json=data, timeout=60)
        logger.debug(f"LLaVA server response: {response.status_code} - {response.text}")
        
        if response.status_code == 200:
            result = response.json()
            return result.get('description')
        else:
            logger.error(f"LLaVA server error: {response.status_code} - {response.text}")
            return None
            
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to get description from LLaVA: {e}")
        return None


def extract_exif_data(image: Image.Image) -> Dict:
    """Extract EXIF data from image."""
    exif_data = {}
    
    try:
        exif = image._getexif()
        if exif:
            for tag_id, value in exif.items():
                tag = TAGS.get(tag_id, tag_id)
                # Convert bytes to string
                if isinstance(value, bytes):
                    try:
                        value = value.decode()
                    except:
                        value = str(value)
                exif_data[tag] = value
    except Exception as e:
        logger.debug(f"Could not extract EXIF: {e}")
    
    return exif_data


def compute_file_hash(file_path: str) -> str:
    """Compute SHA256 hash of file."""
    sha256 = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            sha256.update(chunk)
    return sha256.hexdigest()


def generate_photo_id(file_path: str) -> str:
    """Generate unique photo ID."""
    return hashlib.md5(file_path.encode()).hexdigest()


def scan_directories(watch_dirs: List[str]) -> Set[str]:
    """Scan directories for image files."""
    image_files = set()
    extensions = tuple(CONFIG['image_extensions'])
    
    for watch_dir in watch_dirs:
        watch_dir = watch_dir.strip()
        if not os.path.exists(watch_dir):
            logger.warning(f"Watch directory does not exist: {watch_dir}")
            continue
        
        for root, _, files in os.walk(watch_dir):
            for file in files:
                if file.lower().endswith(extensions):
                    full_path = os.path.join(root, file)
                    image_files.add(full_path)
    
    return image_files


def process_new_image(file_path: str, db_manager: DatabaseManager, 
                     milvus_manager: MilvusManager) -> bool:
    """Process a new image: generate description and embeddings."""
    try:
        logger.info(f"Processing new image: {file_path}")
        
        # Load image
        image = Image.open(file_path).convert('RGB')
        
        # Generate photo ID
        photo_id = generate_photo_id(file_path)
        
        # Get file info
        file_stat = os.stat(file_path)
        file_size = file_stat.st_size
        width, height = image.size
        
        # Extract EXIF
        exif_data = extract_exif_data(image)
        exif_json = json.dumps(exif_data) if exif_data else None
        
        # Compute file hash
        file_hash = compute_file_hash(file_path)
        
        # Get description from LLaVA
        # description = get_image_description(file_path)
        # if not description:
        #     logger.warning(f"Could not get description for {file_path}, using placeholder")
        #     description = "Image"
        description = "Image"
        
        # Generate image embedding
        image_embedding = get_image_embedding(image)
        image_embedding_id = f"{photo_id}_img"
        
        # Generate text embedding
        # text_embedding = get_text_embedding(description)
        text_embedding_id = f"{photo_id}_txt"
        
        # Store embeddings in Milvus
        milvus_manager.insert_embedding(
            CONFIG['collections']['image_embeddings']['name'],
            image_embedding_id,
            photo_id,
            image_embedding
        )
        
        # milvus_manager.insert_embedding(
        #     CONFIG['collections']['text_embeddings']['name'],
        #     text_embedding_id,
        #     photo_id,
        #     text_embedding
        # )
        
        # Store metadata in SQLite
        photo_data = {
            'photo_id': photo_id,
            'file_path': file_path,
            'description': description,
            'file_size': file_size,
            'width': width,
            'height': height,
            'exif_data': exif_json,
            'image_embedding_id': image_embedding_id,
            'text_embedding_id': text_embedding_id,
            'file_hash': file_hash
        }
        
        db_manager.insert_photo(photo_data)
        
        logger.info(f"Successfully processed: {file_path}")
        return True
        
    except Exception as e:
        logger.error(f"Error processing {file_path}: {e}", exc_info=True)
        return False


def process_deleted_image(file_path: str, db_manager: DatabaseManager,
                         milvus_manager: MilvusManager):
    """Process a deleted image: remove from database and Milvus."""
    try:
        logger.info(f"Processing deleted image: {file_path}")
        
        # Get photo data
        photo = db_manager.get_photo_by_path(file_path)
        
        if photo:
            photo_id = photo['photo_id']
            
            # Delete from Milvus
            milvus_manager.delete_by_photo_id(
                CONFIG['collections']['image_embeddings']['name'],
                photo_id
            )
            milvus_manager.delete_by_photo_id(
                CONFIG['collections']['text_embeddings']['name'],
                photo_id
            )
            
            # Delete from database
            db_manager.delete_photo(file_path)
            
            logger.info(f"Successfully removed: {file_path}")
        
    except Exception as e:
        logger.error(f"Error processing deleted image {file_path}: {e}")


def watch_loop(db_manager: DatabaseManager, milvus_manager: MilvusManager):
    """Main watch loop."""
    logger.info("Starting watch loop")
    logger.info(f"Watching directories: {WATCH_DIRS}")
    logger.info(f"Poll interval: {POLL_INTERVAL} seconds")
    
    while True:
        try:
            # Scan directories
            current_files = scan_directories(WATCH_DIRS)
            
            # Get database files
            db_files = db_manager.get_all_photo_paths()
            
            # Find new files
            new_files = current_files - db_files
            
            # Find deleted files
            deleted_files = db_files - current_files
            
            # Process new files
            if new_files:
                logger.info(f"Found {len(new_files)} new image(s)")
                for file_path in new_files:
                    process_new_image(file_path, db_manager, milvus_manager)
            
            # Process deleted files
            if deleted_files:
                logger.info(f"Found {len(deleted_files)} deleted image(s)")
                for file_path in deleted_files:
                    process_deleted_image(file_path, db_manager, milvus_manager)
            
            if not new_files and not deleted_files:
                logger.debug("No changes detected")
            
            # Sleep
            time.sleep(POLL_INTERVAL)
            
        except KeyboardInterrupt:
            logger.info("Received interrupt signal, shutting down...")
            break
        except Exception as e:
            logger.error(f"Error in watch loop: {e}", exc_info=True)
            time.sleep(POLL_INTERVAL)


def main():
    """Main entry point."""
    logger.info("=== Photo Watcher Service Starting ===")
    logger.info(f"Milvus: {MILVUS_HOST}:{MILVUS_PORT}")
    logger.info(f"LLaVA: {LLAVA_HOST}:{LLAVA_PORT}")
    logger.info(f"Database: {DB_PATH}")
    
    # Initialize database
    db_manager = DatabaseManager(DB_PATH)
    
    # Connect to Milvus
    milvus_manager = MilvusManager(MILVUS_HOST, MILVUS_PORT)
    
    # Load CLIP model
    load_clip_model()
    
    # Start watch loop
    watch_loop(db_manager, milvus_manager)


if __name__ == '__main__':
    main()

