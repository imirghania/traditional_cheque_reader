# 🏦 Bank Cheque OCR System

A production-grade end-to-end cheque processing system combining **Siamese Networks** for template matching and **OCR** for field extraction.

---

## 📐 Architecture Overview

```
User uploads cheque (Streamlit)
         │
         ▼
FastAPI Backend
    ├─ Generate embedding (Siamese Network / ResNet18)
    ├─ Cosine similarity match against MongoDB templates
    ├─ Retrieve matching template annotations
    ├─ Crop annotated regions from cheque image
    └─ Run OCR on each crop (Tesseract / EasyOCR)
         │
         ▼
Return structured JSON with extracted fields
         │
         ▼
Display in Streamlit UI
```

---

## 📂 Project Structure

```
cheque_ocr_system/
│
├── backend/
│   ├── main.py              ← FastAPI app entry point
│   ├── database.py          ← MongoDB async initialization (Beanie)
│   ├── config.py            ← Pydantic settings (env vars)
│   ├── models/
│   │   ├── __init__.py
│   │   └── cheque_template.py   ← Beanie document models
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── templates.py     ← Template CRUD endpoints
│   │   └── processing.py    ← Cheque processing endpoint
│   ├── services/
│   │   ├── __init__.py
│   │   └── cheque_service.py    ← Business logic / pipeline
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── siamese_network.py   ← PyTorch model + ContrastiveLoss
│   │   └── embedding_service.py ← Embedding generation + matching
│   └── ocr/
│       ├── __init__.py
│       ├── ocr_engine.py    ← OCR abstraction layer
│       └── image_utils.py   ← Crop + preprocess helpers
│
├── frontend/
│   └── app.py               ← Streamlit UI
│
├── training/
│   ├── __init__.py
│   └── train_siamese.py     ← Full training script
│
├── data/
│   ├── templates/           ← Stored template images
│   └── uploads/             ← Temporary upload directory
│
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. System Dependencies

```bash
# Ubuntu / Debian
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng libgl1-mesa-glx

# macOS
brew install tesseract

# Verify
tesseract --version
```

### 2. Python Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Variables

```bash
cp .env.example .env
# Edit .env as needed
nano .env
```

| Variable        | Default                                  | Description               |
| --------------- | ---------------------------------------- | ------------------------- |
| `MONGO_URI`     | `mongodb://localhost:27017`              | MongoDB connection string |
| `MONGO_DB_NAME` | `cheque_ocr`                             | Database name             |
| `TEMPLATES_DIR` | `data/templates`                         | Template image storage    |
| `UPLOADS_DIR`   | `data/uploads`                           | Temp upload directory     |
| `MODEL_PATH`    | `training/checkpoints/siamese_model.pth` | Model checkpoint          |
| `OCR_ENGINE`    | `tesseract`                              | `tesseract` or `easyocr`  |
| `EMBEDDING_DIM` | `128`                                    | Siamese embedding size    |

### 4. MongoDB

```bash
# Local MongoDB (Docker - easiest)
docker run -d \
  --name cheque-mongo \
  -p 27017:27017 \
  -v $(pwd)/data/mongo:/data/db \
  mongo:7.0

# Verify connection
docker exec cheque-mongo mongosh --eval "db.adminCommand('ping')"
```

Or use MongoDB Atlas (set `MONGO_URI` to your Atlas connection string).

---

## 🚀 Running the System

### Terminal 1: FastAPI Backend

```bash
# From project root
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

API docs available at: http://localhost:8000/docs

### Terminal 2: Streamlit Frontend

```bash
streamlit run frontend/app.py
```

UI available at: http://localhost:8501

---

## 🤖 Model Training

### Data Preparation

Organize training images by cheque type (bank name):

```
training/data/
├── hsbc/
│   ├── cheque_001.jpg
│   ├── cheque_002.jpg
│   └── cheque_003.jpg
├── barclays/
│   ├── cheque_001.jpg
│   └── cheque_002.jpg
└── natwest/
    └── ...
```

**Minimum**: 2 classes × 2 images. Recommended: 5+ images per class.

### Run Training

```bash
python -m training.train_siamese
```

Training configuration (edit `training/train_siamese.py`):
| Parameter | Default | Description |
|-----------|---------|-------------|
| `EPOCHS` | 30 | Training epochs |
| `BATCH_SIZE` | 16 | Batch size |
| `LEARNING_RATE` | 1e-4 | AdamW learning rate |
| `MARGIN` | 1.0 | Contrastive loss margin |
| `EMBEDDING_DIM` | 128 | Must match `.env` |

### After Training

1. Restart the FastAPI server (model reloads on startup)
2. Re-generate embeddings for existing templates by re-uploading them or via a management script

### When to Retrain

- When adding a **new bank/cheque type** (add 3+ images, then retrain)
- When match accuracy drops
- After collecting 50+ annotated samples for better generalization

---

## 🔌 API Reference

### Upload Template

```bash
curl -X POST http://localhost:8000/templates/upload \
     -F "file=@/path/to/cheque_template.jpg"
```

### Save Annotations

```bash
curl -X POST http://localhost:8000/templates/TEMPLATE_ID/annotate \
     -H "Content-Type: application/json" \
     -d '{
       "annotations": [
         {
           "field_name": "payee_name",
           "x_min": 120, "y_min": 210,
           "x_max": 520, "y_max": 260
         },
         {
           "field_name": "amount",
           "x_min": 650, "y_min": 280,
           "x_max": 900, "y_max": 325
         },
         {
           "field_name": "date",
           "x_min": 700, "y_min": 110,
           "x_max": 950, "y_max": 155
         },
         {
           "field_name": "account_number",
           "x_min": 100, "y_min": 380,
           "x_max": 320, "y_max": 415
         }
       ]
     }'
```

### List Templates

```bash
curl http://localhost:8000/templates/
```

### Process a Cheque

```bash
curl -X POST http://localhost:8000/process/ \
     -F "file=@/path/to/my_cheque.jpg" \
     -F "similarity_threshold=0.6"
```

### Example Response

```json
{
  "matched_template_id": "66a1b2c3d4e5f678abcdef01",
  "matched_template_filename": "hsbc_cheque_template.jpg",
  "similarity_score": 0.9231,
  "extracted_fields": {
    "payee_name": "John Smith",
    "amount": "£1,250.00",
    "date": "01/07/2024",
    "account_number": "12345678",
    "sort_code": "40-00-01"
  },
  "processing_time_ms": 342.5
}
```

### Health Check

```bash
curl http://localhost:8000/health
```

---

## 🗄️ MongoDB Document Example

```json
{
  "_id": "66a1b2c3d4e5f678abcdef01",
  "image_filename": "hsbc_cheque_template.jpg",
  "image_path": "data/templates/hsbc_cheque_template.jpg",
  "annotations": [
    {
      "field_name": "payee_name",
      "x_min": 120.0,
      "y_min": 210.0,
      "x_max": 520.0,
      "y_max": 260.0
    },
    {
      "field_name": "amount",
      "x_min": 650.0,
      "y_min": 280.0,
      "x_max": 900.0,
      "y_max": 325.0
    }
  ],
  "embedding_vector": [0.0821, -0.1435, 0.2901, "... (128 floats total)"],
  "created_at": "2024-07-01T10:30:00.000Z"
}
```

---

## 🧠 Technical Deep Dive

### Siamese Network

A Siamese network has **two identical branches** (shared weights) that each encode an image into an embedding vector.

**Training**: Pairs of images are presented:

- **Positive pair** (label=0): Two cheques from the same bank → embeddings are pulled **close**
- **Negative pair** (label=1): Cheques from different banks → embeddings are pushed **apart**

**Contrastive Loss**:

```
L = (1-Y)/2 * D² + Y/2 * max(0, margin - D)²

Where: Y=0 similar pair, Y=1 dissimilar pair, D = Euclidean distance
```

### Why Cosine Similarity?

1. **Scale-invariant**: Measures angle between vectors, not magnitude — robust to lighting differences
2. **Fast**: L2-normalized embeddings make cosine similarity = dot product (single matrix multiply)
3. **Interpretable**: Range [−1, 1] with 1=identical, 0=unrelated, −1=opposite
4. **High-dim robust**: Works better than Euclidean in 128+ dimensional spaces

### OCR Abstraction

The `BaseOCREngine` interface allows swapping between:

- **Tesseract**: Best for printed text, fast, runs offline
- **EasyOCR**: Better for handwriting, supports 80+ languages, larger model

---

## 🐛 Troubleshooting

| Problem                     | Solution                                                                  |
| --------------------------- | ------------------------------------------------------------------------- |
| `TesseractNotFoundError`    | `sudo apt-get install tesseract-ocr`                                      |
| `Cannot connect to API`     | Ensure FastAPI running: `uvicorn backend.main:app --reload`               |
| `No templates matched`      | Add templates first, or lower `similarity_threshold`                      |
| `MongoDB connection failed` | Check `MONGO_URI` in `.env`, ensure MongoDB is running                    |
| Low OCR accuracy            | Try `OCR_ENGINE=easyocr`, preprocess images, check annotation coordinates |
| CUDA out of memory          | Set `BATCH_SIZE=8` in training config                                     |
