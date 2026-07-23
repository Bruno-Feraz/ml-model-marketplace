"""
Model Manager - Gestione upload, storage, loading modelli
"""

import os
import uuid
import joblib
import pickle
from typing import Dict, Any, Optional
from fastapi import UploadFile
import shutil


class ModelManager:
    """Gestisce storage e loading dei modelli ML"""
    
    def __init__(self, storage_path: str = "./models"):
        self.storage_path = storage_path
        os.makedirs(storage_path, exist_ok=True)
        self.model_cache = {}  # In-memory cache
    
    async def save_model(self, file: UploadFile, metadata: Dict[str, Any]) -> str:
        """Salva modello e ritorna model_id"""
        
        # Genera ID univoco
        model_id = str(uuid.uuid4())
        
        # Path per salvare
        file_ext = os.path.splitext(file.filename)[1]
        model_path = os.path.join(self.storage_path, f"{model_id}{file_ext}")
        
        # Salva file
        with open(model_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        
        # Salva metadata
        meta_path = os.path.join(self.storage_path, f"{model_id}_meta.pkl")
        with open(meta_path, "wb") as f:
            pickle.dump(metadata, f)
        
        return model_id
    
    async def load_model(self, model_id: str) -> Any:
        """Carica modello (con caching)"""
        
        # Check cache
        if model_id in self.model_cache:
            return self.model_cache[model_id]
        
        # Trova file modello
        model_files = [f for f in os.listdir(self.storage_path) if f.startswith(model_id)]
        
        if not model_files:
            raise FileNotFoundError(f"Modello {model_id} non trovato")
        
        model_file = [f for f in model_files if not f.endswith('_meta.pkl')][0]
        model_path = os.path.join(self.storage_path, model_file)
        
        # Load based on extension
        ext = os.path.splitext(model_file)[1]
        
        if ext in ['.pkl', '.joblib']:
            model = joblib.load(model_path)
        elif ext == '.h5':
            from tensorflow import keras
            model = keras.models.load_model(model_path)
        elif ext in ['.pt', '.pth']:
            import torch
            model = torch.load(model_path)
        elif ext == '.onnx':
            import onnxruntime
            model = onnxruntime.InferenceSession(model_path)
        else:
            raise ValueError(f"Formato non supportato: {ext}")
        
        # Cache
        self.model_cache[model_id] = model
        
        return model
    
    async def delete_model(self, model_id: str):
        """Elimina modello da storage"""
        
        # Rimuovi da cache
        if model_id in self.model_cache:
            del self.model_cache[model_id]
        
        # Elimina files
        for filename in os.listdir(self.storage_path):
            if filename.startswith(model_id):
                os.remove(os.path.join(self.storage_path, filename))
    
    def get_model_size(self, model_id: str) -> int:
        """Dimensione modello in bytes"""
        
        model_files = [f for f in os.listdir(self.storage_path) if f.startswith(model_id)]
        
        total_size = 0
        for filename in model_files:
            path = os.path.join(self.storage_path, filename)
            total_size += os.path.getsize(path)
        
        return total_size
