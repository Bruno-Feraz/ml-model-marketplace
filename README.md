# ML Model Marketplace 🤖🏪

Piattaforma full-stack per versioning, deployment e marketplace di modelli Machine Learning con API inference.

## 🎯 Caratteristiche

- **Model Upload**: Supporto scikit-learn, TensorFlow, PyTorch, ONNX
- **Versioning**: Tracking completo con MLflow integration
- **Inference API**: REST endpoint per predizioni real-time
- **Model Registry**: Catalogo searchable con metadata
- **Performance Metrics**: Accuracy, latency, throughput tracking
- **A/B Testing**: Confronto modelli in produzione
- **Monitoring**: Drift detection, performance degradation
- **Marketplace**: Condividi e discover modelli della community

## 🚀 Demo Live

**[🔗 Visualizza Marketplace](https://ml-model-marketplace.vercel.app)**

![Marketplace Interface](./docs/interface.png)

## 📋 Prerequisiti

- Python 3.9+
- Node.js 18+
- MongoDB 6+
- Redis 7+
- Docker (opzionale)

## ⚡ Quick Start

### Opzione 1: Docker Compose (Consigliato)

```bash
docker-compose up
```

Accedi:
- Frontend: `http://localhost:3000`
- API: `http://localhost:8000`
- MLflow UI: `http://localhost:5000`

### Opzione 2: Installazione Locale

```bash
# MongoDB
docker run -d -p 27017:27017 mongo:6

# MLflow server
mlflow server --host 0.0.0.0 --port 5000

# Backend API
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload

# Frontend
cd frontend
npm install
npm run dev
```

## 🏗️ Architettura

```
ml-model-marketplace/
├── backend/              # FastAPI backend
│   ├── api/             # API endpoints
│   ├── models/          # Model management
│   ├── inference/       # Prediction engine
│   ├── registry/        # Model registry
│   └── monitoring/      # Performance tracking
├── frontend/            # Next.js frontend
│   ├── app/
│   │   ├── marketplace/ # Browse models
│   │   ├── upload/      # Upload interface
│   │   └── models/      # Model details
├── mlflow/              # MLflow tracking
└── notebooks/           # Example notebooks
```

## 📊 Features Implementate

### 1. Model Upload & Registration
```python
# Upload modello con metadata
POST /api/models/upload
{
  "name": "iris_classifier",
  "framework": "scikit-learn",
  "task": "classification",
  "metrics": {"accuracy": 0.95},
  "tags": ["iris", "svm"]
}
```

### 2. Model Versioning
- Auto-versioning (v1, v2, v3...)
- Compare versions
- Rollback capabilities
- Change history

### 3. Inference API
```python
# Predizione real-time
POST /api/models/{model_id}/predict
{
  "data": [[5.1, 3.5, 1.4, 0.2]]
}

# Response
{
  "predictions": ["setosa"],
  "probabilities": [0.98],
  "latency_ms": 12
}
```

### 4. Model Marketplace
- Browse modelli pubblici
- Search & filters
- Star/rating system
- Download & deploy

### 5. Performance Monitoring
- Request count
- Average latency
- Error rate
- Drift detection

## 🔌 API Endpoints

### Models
```typescript
GET    /api/models              # Lista modelli
POST   /api/models/upload       # Upload modello
GET    /api/models/:id          # Dettagli modello
PUT    /api/models/:id          # Aggiorna modello
DELETE /api/models/:id          # Elimina modello
GET    /api/models/:id/versions # Versioni modello
```

### Inference
```typescript
POST   /api/models/:id/predict  # Predizione
POST   /api/batch/predict       # Batch prediction
GET    /api/models/:id/metrics  # Performance metrics
```

### Marketplace
```typescript
GET    /api/marketplace         # Modelli pubblici
POST   /api/marketplace/search  # Search modelli
GET    /api/marketplace/:id     # Dettagli pubblico
POST   /api/models/:id/publish  # Pubblica modello
```

## 🧪 Testing

```bash
# Backend tests
cd backend
pytest tests/ --cov

# Frontend tests
cd frontend
npm test

# Load testing
locust -f tests/load_test.py

# Model validation
python scripts/validate_model.py model.pkl
```

## 📦 Tecnologie

**Backend:**
- FastAPI - REST API framework
- MLflow - Model tracking & registry
- scikit-learn - ML library
- TensorFlow/PyTorch - Deep learning
- ONNX - Model interoperability
- Celery - Async tasks
- Redis - Caching

**Frontend:**
- Next.js 14 - React framework
- TypeScript - Type safety
- Tailwind CSS - Styling
- Chart.js - Visualizations
- React Query - Data fetching

**Storage:**
- MongoDB - Model metadata
- S3/MinIO - Model artifacts
- MLflow - Experiment tracking

**ML Stack:**
- scikit-learn - Classical ML
- XGBoost - Gradient boosting
- TensorFlow - Deep learning
- PyTorch - Deep learning
- ONNX Runtime - Inference

## 🤖 Supported Frameworks

| Framework | Format | Status |
|-----------|--------|--------|
| scikit-learn | .pkl | ✅ |
| TensorFlow | SavedModel | ✅ |
| PyTorch | .pt/.pth | ✅ |
| XGBoost | .json/.ubj | ✅ |
| ONNX | .onnx | ✅ |
| Keras | .h5 | ✅ |

## 💾 Database Schema

```javascript
// MongoDB Collections

models {
  _id, name, description, framework,
  task_type, created_by, created_at,
  current_version, is_public, tags,
  metrics, downloads, stars
}

versions {
  _id, model_id, version, 
  artifact_path, size, checksum,
  metrics, created_at, status
}

predictions {
  _id, model_id, version,
  input_data, prediction, 
  latency_ms, timestamp
}
```

## 🎨 UI Features

- Model upload wizard
- Interactive model explorer
- Prediction playground
- Performance dashboards
- Version comparison
- Marketplace browser
- User profiles
- Activity feed

## 📈 Model Metrics Tracked

- **Performance**: Accuracy, precision, recall, F1
- **Inference**: Latency p50/p95/p99, throughput
- **Usage**: Request count, active users
- **Quality**: Drift score, prediction confidence
- **Business**: ROI, cost per prediction

## 🔐 Security & Governance

- Model signing & verification
- Access control (RBAC)
- Audit logging
- Rate limiting
- Input validation
- Model explainability

## 🚀 Deployment Options

### Single Model
```bash
# Deploy come container standalone
docker run -p 8000:8000 model-server:latest
```

### Batch Inference
```bash
# Processing batch su Spark/Dask
python batch_inference.py --input s3://data/ --output s3://results/
```

### Real-time API
```bash
# Deploy su Kubernetes
kubectl apply -f k8s/deployment.yaml
```

## 🤝 Competenze Dimostrate

✅ **Machine Learning**: Training, evaluation, deployment  
✅ **MLOps**: Versioning, monitoring, CI/CD per ML  
✅ **Full Stack**: FastAPI + Next.js integration  
✅ **Scalability**: Async processing, caching, load balancing  
✅ **Data Engineering**: Pipeline ML, feature engineering  
✅ **Cloud**: S3 storage, containerization

## 📚 Example Use Cases

### Image Classification
```python
# Upload ResNet model
model = load_resnet50()
upload_model(model, task="image_classification")

# Inference
predict_image("cat.jpg")  # → "cat" (0.95)
```

### Time Series Forecasting
```python
# LSTM per stock prediction
model = build_lstm_model()
upload_model(model, task="forecasting")

# Predict next 7 days
forecast = predict_timeseries(historical_data, horizon=7)
```

### NLP Sentiment
```python
# BERT fine-tuned
model = load_bert_sentiment()
upload_model(model, task="sentiment_analysis")

# Analyze text
sentiment = predict_text("I love this product!")  # → positive (0.92)
```

## 📄 Licenza

MIT License

## 👤 Autore

**Bruno Ferr**  
[GitHub](https://github.com/brunoferr) | [LinkedIn](https://linkedin.com/in/brunoferr)
