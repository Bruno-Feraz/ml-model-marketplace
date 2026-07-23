"""
ML Model Marketplace - Backend API
FastAPI application for model management, versioning, and inference
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os
from datetime import datetime

from models.model_manager import ModelManager
from inference.predictor import Predictor
from registry.model_registry import ModelRegistry

app = FastAPI(
    title="ML Model Marketplace API",
    version="1.0.0",
    description="API for ML model management, versioning, and inference"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
model_manager = ModelManager()
predictor = Predictor()
registry = ModelRegistry()


class ModelMetadata(BaseModel):
    name: str
    description: Optional[str] = ""
    framework: str  # scikit-learn, tensorflow, pytorch, etc.
    task: str  # classification, regression, clustering, etc.
    tags: List[str] = []
    metrics: Dict[str, float] = {}
    is_public: bool = False


class PredictionRequest(BaseModel):
    data: List[List[float]]  # 2D array for batch predictions
    return_probabilities: bool = False


@app.get("/")
async def root():
    return {
        "message": "ML Model Marketplace API",
        "version": "1.0.0",
        "endpoints": [
            "/models", "/models/upload", "/models/{id}/predict",
            "/marketplace", "/registry"
        ]
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/api/models/upload")
async def upload_model(
    file: UploadFile = File(...),
    metadata: str = ""
):
    """Upload e registra nuovo modello"""
    try:
        import json
        meta = json.loads(metadata) if metadata else {}
        
        # Valida formato file
        allowed_extensions = ['.pkl', '.h5', '.pt', '.pth', '.onnx', '.joblib']
        file_ext = os.path.splitext(file.filename)[1].lower()
        
        if file_ext not in allowed_extensions:
            raise HTTPException(400, f"Formato non supportato: {file_ext}")
        
        # Salva file
        model_id = await model_manager.save_model(file, meta)
        
        # Registra nel registry
        model_info = await registry.register_model(model_id, meta)
        
        return {
            "success": True,
            "model_id": model_id,
            "model_info": model_info,
            "message": "Modello caricato con successo"
        }
        
    except Exception as e:
        raise HTTPException(500, f"Errore upload: {str(e)}")


@app.get("/api/models")
async def list_models(
    skip: int = 0,
    limit: int = 20,
    framework: Optional[str] = None,
    task: Optional[str] = None,
    tags: Optional[str] = None
):
    """Lista modelli con filtri"""
    try:
        filters = {}
        if framework:
            filters['framework'] = framework
        if task:
            filters['task'] = task
        if tags:
            filters['tags'] = {'$in': tags.split(',')}
        
        models = await registry.list_models(filters, skip, limit)
        total = await registry.count_models(filters)
        
        return {
            "models": models,
            "total": total,
            "skip": skip,
            "limit": limit
        }
        
    except Exception as e:
        raise HTTPException(500, f"Errore lista modelli: {str(e)}")


@app.get("/api/models/{model_id}")
async def get_model(model_id: str):
    """Dettagli modello specifico"""
    try:
        model_info = await registry.get_model(model_id)
        
        if not model_info:
            raise HTTPException(404, "Modello non trovato")
        
        # Aggiungi statistiche uso
        stats = await registry.get_model_stats(model_id)
        model_info['stats'] = stats
        
        return model_info
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Errore: {str(e)}")


@app.post("/api/models/{model_id}/predict")
async def predict(
    model_id: str,
    request: PredictionRequest,
    background_tasks: BackgroundTasks
):
    """Inferenza real-time"""
    try:
        import time
        start_time = time.time()
        
        # Carica modello (con caching)
        model = await model_manager.load_model(model_id)
        
        # Predizione
        predictions = predictor.predict(
            model,
            request.data,
            return_probabilities=request.return_probabilities
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Log predizione in background
        background_tasks.add_task(
            registry.log_prediction,
            model_id,
            len(request.data),
            latency_ms
        )
        
        return {
            "model_id": model_id,
            "predictions": predictions['predictions'],
            "probabilities": predictions.get('probabilities'),
            "latency_ms": round(latency_ms, 2),
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(500, f"Errore predizione: {str(e)}")


@app.get("/api/models/{model_id}/metrics")
async def get_model_metrics(model_id: str, period: str = "24h"):
    """Performance metrics del modello"""
    try:
        metrics = await registry.get_performance_metrics(model_id, period)
        return {
            "model_id": model_id,
            "period": period,
            "metrics": metrics
        }
    except Exception as e:
        raise HTTPException(500, f"Errore metrics: {str(e)}")


@app.get("/api/models/{model_id}/versions")
async def get_model_versions(model_id: str):
    """Lista versioni modello"""
    try:
        versions = await registry.get_versions(model_id)
        return {
            "model_id": model_id,
            "versions": versions
        }
    except Exception as e:
        raise HTTPException(500, f"Errore versioni: {str(e)}")


@app.delete("/api/models/{model_id}")
async def delete_model(model_id: str):
    """Elimina modello"""
    try:
        await model_manager.delete_model(model_id)
        await registry.delete_model(model_id)
        
        return {"success": True, "message": "Modello eliminato"}
        
    except Exception as e:
        raise HTTPException(500, f"Errore eliminazione: {str(e)}")


@app.get("/api/marketplace")
async def marketplace(
    skip: int = 0,
    limit: int = 20,
    search: Optional[str] = None,
    sort_by: str = "downloads"
):
    """Marketplace - modelli pubblici"""
    try:
        filters = {"is_public": True}
        
        if search:
            filters['$or'] = [
                {'name': {'$regex': search, '$options': 'i'}},
                {'description': {'$regex': search, '$options': 'i'}},
                {'tags': {'$regex': search, '$options': 'i'}}
            ]
        
        sort = {sort_by: -1} if sort_by else None
        
        models = await registry.list_models(filters, skip, limit, sort)
        total = await registry.count_models(filters)
        
        return {
            "models": models,
            "total": total,
            "skip": skip,
            "limit": limit
        }
        
    except Exception as e:
        raise HTTPException(500, f"Errore marketplace: {str(e)}")


@app.post("/api/models/{model_id}/publish")
async def publish_model(model_id: str):
    """Pubblica modello nel marketplace"""
    try:
        await registry.update_model(model_id, {"is_public": True})
        return {"success": True, "message": "Modello pubblicato"}
    except Exception as e:
        raise HTTPException(500, f"Errore pubblicazione: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
