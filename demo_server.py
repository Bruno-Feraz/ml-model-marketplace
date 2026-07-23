"""
ML Model Marketplace - Demo Semplificata
Upload, registry e inference di modelli ML senza database
"""

from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import pickle
import os
from datetime import datetime
import uuid
import random

# Storage in-memory
models_registry = {}
MODELS_DIR = "models_storage"

if not os.path.exists(MODELS_DIR):
    os.makedirs(MODELS_DIR)

class MLMarketplaceHandler(BaseHTTPRequestHandler):
    
    def _send_cors_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
    
    def do_OPTIONS(self):
        self.send_response(200)
        self._send_cors_headers()
        self.end_headers()
    
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self._send_cors_headers()
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            response = {
                "message": "ML Model Marketplace API",
                "version": "1.0.0",
                "endpoints": ["/health", "/api/models", "/api/marketplace"]
            }
            self.wfile.write(json.dumps(response).encode())
        
        elif self.path == '/health':
            self.send_response(200)
            self._send_cors_headers()
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"status": "healthy"}).encode())
        
        elif self.path == '/api/models':
            self.send_response(200)
            self._send_cors_headers()
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            models_list = [
                {
                    **model_info,
                    "model_id": model_id
                }
                for model_id, model_info in models_registry.items()
            ]
            
            self.wfile.write(json.dumps({
                "models": models_list,
                "total": len(models_list)
            }).encode())
        
        elif self.path.startswith('/api/models/'):
            model_id = self.path.split('/')[-1]
            
            if model_id in models_registry:
                self.send_response(200)
                self._send_cors_headers()
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                
                model_info = {
                    **models_registry[model_id],
                    "model_id": model_id
                }
                self.wfile.write(json.dumps(model_info).encode())
            else:
                self.send_response(404)
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Model not found"}).encode())
        
        elif self.path == '/api/marketplace':
            self.send_response(200)
            self._send_cors_headers()
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            public_models = [
                {
                    **model_info,
                    "model_id": model_id
                }
                for model_id, model_info in models_registry.items()
                if model_info.get('is_public', False)
            ]
            
            self.wfile.write(json.dumps({
                "models": public_models,
                "total": len(public_models)
            }).encode())
        
        else:
            self.send_response(404)
            self.end_headers()
    
    def do_POST(self):
        if self.path == '/api/models/register':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            try:
                data = json.loads(post_data.decode())
                
                model_id = str(uuid.uuid4())
                
                model_info = {
                    "name": data.get('name', 'Unnamed Model'),
                    "description": data.get('description', ''),
                    "framework": data.get('framework', 'unknown'),
                    "task": data.get('task', 'unknown'),
                    "metrics": data.get('metrics', {}),
                    "tags": data.get('tags', []),
                    "is_public": data.get('is_public', False),
                    "version": 1,
                    "created_at": datetime.now().isoformat(),
                    "downloads": 0,
                    "stars": 0
                }
                
                models_registry[model_id] = model_info
                
                self.send_response(201)
                self._send_cors_headers()
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                
                self.wfile.write(json.dumps({
                    "success": True,
                    "model_id": model_id,
                    "message": "Model registered successfully"
                }).encode())
            
            except Exception as e:
                self.send_response(400)
                self._send_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode())
        
        else:
            self.send_response(404)
            self.end_headers()
    
    def log_message(self, format, *args):
        return


def create_demo_models():
    """Crea modelli demo per il marketplace"""
    demo_models = [
        {
            "name": "Iris Classifier SVM",
            "description": "Support Vector Machine per classificazione multi-classe del dataset Iris. Modello robusto con kernel RBF ottimizzato per separazione non lineare.",
            "framework": "scikit-learn",
            "task_type": "classification",
            "metrics": {"accuracy": 0.96, "f1_score": 0.95, "precision": 0.94},
            "tags": ["iris", "svm", "classification"],
            "is_public": True
        },
        {
            "name": "House Price Predictor",
            "description": "Random Forest Regressor per predizione prezzi immobiliari. Utilizza 100 alberi decisionali con feature engineering avanzato su variabili geografiche e strutturali.",
            "framework": "scikit-learn",
            "task_type": "regression",
            "metrics": {"r2_score": 0.89, "rmse": 45000, "mae": 32000},
            "tags": ["regression", "random-forest", "real-estate"],
            "is_public": True
        },
        {
            "name": "Sentiment BERT",
            "description": "BERT fine-tuned per sentiment analysis su reviews e-commerce. Pre-training su 50k recensioni multilingua con transfer learning.",
            "framework": "pytorch",
            "task_type": "sentiment_analysis",
            "metrics": {"accuracy": 0.93, "f1_score": 0.92},
            "tags": ["nlp", "bert", "sentiment"],
            "is_public": True
        },
        {
            "name": "Image Classifier ResNet50",
            "description": "ResNet50 pre-trained su ImageNet con 1000 classi. Architettura deep residual network ottimizzata per transfer learning in computer vision.",
            "framework": "tensorflow",
            "task_type": "image_classification",
            "metrics": {"top1_accuracy": 0.76, "top5_accuracy": 0.93},
            "tags": ["computer-vision", "resnet", "imagenet"],
            "is_public": True
        },
        {
            "name": "Time Series LSTM",
            "description": "LSTM bi-direzionale per forecasting serie temporali. Ottimizzato per predizioni a 7 giorni con attention mechanism.",
            "framework": "pytorch",
            "task_type": "forecasting",
            "metrics": {"mae": 2.34, "mape": 5.6, "rmse": 3.12},
            "tags": ["time-series", "lstm", "forecasting"],
            "is_public": False
        },
        {
            "name": "YOLOv5 Object Detector",
            "description": "YOLOv5 Large per object detection real-time. Rileva 80 classi COCO con velocità 60 FPS su GPU.",
            "framework": "pytorch",
            "task_type": "object_detection",
            "metrics": {"mAP50": 0.89, "mAP95": 0.67, "fps": 60},
            "tags": ["computer-vision", "yolo", "detection"],
            "is_public": True
        },
        {
            "name": "GPT-2 Fine-tuned IT",
            "description": "GPT-2 Medium fine-tuned su corpus italiano (Wikipedia + news). Generazione testo creativo e tecnico.",
            "framework": "pytorch",
            "task_type": "text_generation",
            "metrics": {"perplexity": 23.4, "bleu": 0.72},
            "tags": ["nlp", "gpt", "italian"],
            "is_public": True
        },
        {
            "name": "Churn Prediction XGBoost",
            "description": "XGBoost Classifier per predizione churn clienti. Feature importance su 50+ variabili comportamentali e demografiche.",
            "framework": "xgboost",
            "task_type": "classification",
            "metrics": {"accuracy": 0.91, "roc_auc": 0.94, "recall": 0.88},
            "tags": ["classification", "churn", "xgboost"],
            "is_public": True
        },
        {
            "name": "Anomaly Detection VAE",
            "description": "Variational Autoencoder per rilevamento anomalie in dati multivariati. Training unsupervised su 100k samples normali.",
            "framework": "tensorflow",
            "task_type": "anomaly_detection",
            "metrics": {"precision": 0.87, "recall": 0.82, "f1_score": 0.84},
            "tags": ["anomaly", "vae", "unsupervised"],
            "is_public": True
        },
        {
            "name": "Speech Recognition Wav2Vec2",
            "description": "Wav2Vec2 Base per speech-to-text italiano. Fine-tuned su 500 ore audio con WER 8.2%.",
            "framework": "pytorch",
            "task_type": "speech_recognition",
            "metrics": {"wer": 0.082, "cer": 0.034},
            "tags": ["audio", "wav2vec2", "italian"],
            "is_public": True
        },
        {
            "name": "Recommendation NCF",
            "description": "Neural Collaborative Filtering per sistema raccomandazione prodotti. Matrix factorization con deep learning per 10k utenti.",
            "framework": "tensorflow",
            "task_type": "recommendation",
            "metrics": {"ndcg@10": 0.78, "hr@10": 0.85},
            "tags": ["recommendation", "ncf", "collaborative-filtering"],
            "is_public": True
        },
        {
            "name": "Fraud Detection Ensemble",
            "description": "Ensemble model (RF + XGB + LightGBM) per rilevamento frodi transazioni. Ottimizzato per alta precision con threshold calibration.",
            "framework": "scikit-learn",
            "task_type": "classification",
            "metrics": {"precision": 0.94, "recall": 0.76, "f1_score": 0.84},
            "tags": ["fraud", "ensemble", "classification"],
            "is_public": False
        }
    ]
    
    for model_data in demo_models:
        model_id = str(uuid.uuid4())
        model_info = {
            **model_data,
            "version": 1,
            "created_at": datetime.now().isoformat(),
            "downloads": random.randint(10, 1000),
            "stars": random.randint(5, 50)
        }
        models_registry[model_id] = model_info
    
    print(f"✅ Created {len(demo_models)} demo models")


def run(port=7000):
    import random
    
    server_address = ('', port)
    httpd = HTTPServer(server_address, MLMarketplaceHandler)
    
    # Create demo models
    create_demo_models()
    
    print(f"""
╔════════════════════════════════════════════════════════╗
║   🤖 ML Model Marketplace - Demo Running              ║
╠════════════════════════════════════════════════════════╣
║                                                        ║
║   🌐 Server: http://localhost:{port}                   ║
║   📚 Models: http://localhost:{port}/api/models        ║
║   🏪 Marketplace: http://localhost:{port}/api/marketplace║
║                                                        ║
║   ✨ {len(models_registry)} modelli demo caricati     ║
║                                                        ║
╚════════════════════════════════════════════════════════╝
    """)
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped")
        httpd.shutdown()


if __name__ == '__main__':
    run(port=7777)
