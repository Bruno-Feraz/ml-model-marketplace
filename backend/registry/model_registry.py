"""
Model Registry - MongoDB backend per metadata modelli
"""

import os
from typing import Dict, Any, List, Optional
from motor.motor_asyncio import AsyncIOMotorClient
from datetime import datetime, timedelta
import uuid


class ModelRegistry:
    """Registry per metadata e statistiche modelli"""
    
    def __init__(self):
        mongo_url = os.getenv("MONGODB_URL", "mongodb://localhost:27017/ml_marketplace")
        self.client = AsyncIOMotorClient(mongo_url)
        self.db = self.client.get_default_database()
        self.models = self.db.models
        self.predictions = self.db.predictions
    
    async def register_model(self, model_id: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Registra nuovo modello"""
        
        doc = {
            "_id": model_id,
            "name": metadata.get("name", "Unnamed Model"),
            "description": metadata.get("description", ""),
            "framework": metadata.get("framework", "unknown"),
            "task": metadata.get("task", "unknown"),
            "tags": metadata.get("tags", []),
            "metrics": metadata.get("metrics", {}),
            "is_public": metadata.get("is_public", False),
            "version": 1,
            "created_at": datetime.utcnow(),
            "updated_at": datetime.utcnow(),
            "downloads": 0,
            "stars": 0,
            "prediction_count": 0,
        }
        
        await self.models.insert_one(doc)
        return doc
    
    async def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        """Recupera info modello"""
        return await self.models.find_one({"_id": model_id})
    
    async def list_models(
        self,
        filters: Dict[str, Any] = {},
        skip: int = 0,
        limit: int = 20,
        sort: Optional[Dict[str, int]] = None
    ) -> List[Dict[str, Any]]:
        """Lista modelli con filtri"""
        
        cursor = self.models.find(filters)
        
        if sort:
            cursor = cursor.sort(list(sort.items()))
        else:
            cursor = cursor.sort("created_at", -1)
        
        cursor = cursor.skip(skip).limit(limit)
        
        return await cursor.to_list(length=limit)
    
    async def count_models(self, filters: Dict[str, Any] = {}) -> int:
        """Conta modelli con filtri"""
        return await self.models.count_documents(filters)
    
    async def update_model(self, model_id: str, updates: Dict[str, Any]):
        """Aggiorna modello"""
        updates["updated_at"] = datetime.utcnow()
        await self.models.update_one(
            {"_id": model_id},
            {"$set": updates}
        )
    
    async def delete_model(self, model_id: str):
        """Elimina modello"""
        await self.models.delete_one({"_id": model_id})
        await self.predictions.delete_many({"model_id": model_id})
    
    async def log_prediction(
        self,
        model_id: str,
        num_samples: int,
        latency_ms: float
    ):
        """Log predizione per statistiche"""
        
        doc = {
            "_id": str(uuid.uuid4()),
            "model_id": model_id,
            "num_samples": num_samples,
            "latency_ms": latency_ms,
            "timestamp": datetime.utcnow(),
        }
        
        await self.predictions.insert_one(doc)
        
        # Incrementa counter
        await self.models.update_one(
            {"_id": model_id},
            {"$inc": {"prediction_count": num_samples}}
        )
    
    async def get_model_stats(self, model_id: str) -> Dict[str, Any]:
        """Statistiche uso modello"""
        
        # Predictions nelle ultime 24h
        since = datetime.utcnow() - timedelta(hours=24)
        
        pipeline = [
            {"$match": {"model_id": model_id, "timestamp": {"$gte": since}}},
            {"$group": {
                "_id": None,
                "total_predictions": {"$sum": "$num_samples"},
                "avg_latency_ms": {"$avg": "$latency_ms"},
                "min_latency_ms": {"$min": "$latency_ms"},
                "max_latency_ms": {"$max": "$latency_ms"},
            }}
        ]
        
        result = await self.predictions.aggregate(pipeline).to_list(length=1)
        
        if result:
            return result[0]
        else:
            return {
                "total_predictions": 0,
                "avg_latency_ms": 0,
                "min_latency_ms": 0,
                "max_latency_ms": 0,
            }
    
    async def get_performance_metrics(self, model_id: str, period: str = "24h") -> Dict[str, Any]:
        """Performance metrics per periodo"""
        
        # Parse period
        hours = int(period.rstrip('h'))
        since = datetime.utcnow() - timedelta(hours=hours)
        
        pipeline = [
            {"$match": {"model_id": model_id, "timestamp": {"$gte": since}}},
            {"$group": {
                "_id": {
                    "$dateToString": {
                        "format": "%Y-%m-%d %H:00",
                        "date": "$timestamp"
                    }
                },
                "requests": {"$sum": 1},
                "samples": {"$sum": "$num_samples"},
                "avg_latency": {"$avg": "$latency_ms"},
            }},
            {"$sort": {"_id": 1}}
        ]
        
        results = await self.predictions.aggregate(pipeline).to_list(length=None)
        
        return {
            "timeseries": results,
            "period": period,
        }
    
    async def get_versions(self, model_id: str) -> List[Dict[str, Any]]:
        """Lista versioni modello"""
        # Placeholder - implementare versioning completo
        model = await self.get_model(model_id)
        if model:
            return [{
                "version": model.get("version", 1),
                "created_at": model.get("created_at"),
                "is_current": True,
            }]
        return []
