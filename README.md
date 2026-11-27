# 📰 News Classification System

A complete, portfolio-ready **Intelligent News Classification** project using NLP, Classical ML, and MLOps.

## 🗂️ Project Structure

```
news-classification/
├── data/              raw & processed datasets
├── notebooks/         exploratory notebooks
├── src/
│   ├── data/          dataset loading
│   ├── preprocessing/ text cleaning
│   ├── features/      TF-IDF extraction
│   ├── models/        training & prediction
│   └── evaluation/    metrics & plots
├── api/               FastAPI REST service
├── dashboard/         Streamlit web UI
├── models/            saved model artifacts
├── reports/           evaluation charts & CSV
├── Dockerfile
└── docker-compose.yml
```

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train models
```bash
python src/models/train.py
```
This will:
- Download AG News (120k train / 7.6k test)
- Train Naive Bayes, Logistic Regression, Linear SVM
- Track all experiments in MLflow
- Save the best pipeline to `models/news_classifier.pkl`

### 3. Start the API
```bash
uvicorn api.main:app --reload
```
Open: http://localhost:8000/docs

### 4. Start the Dashboard
```bash
streamlit run dashboard/app.py
```
Open: http://localhost:8501

### 5. View MLflow experiments
```bash
mlflow ui
```
Open: http://localhost:5000

---

## 🐳 Docker

```bash
docker-compose up --build
```
- API: http://localhost:8000
- Dashboard: http://localhost:8501

---

## 🧪 Categories

| Category | Label | Description |
|----------|-------|-------------|
| World    | 0     | International news |
| Sports   | 1     | Sports & athletics |
| Business | 2     | Finance & economy |
| Sci/Tech | 3     | Science & technology |

## 📊 Models

| Model | Method | Val Accuracy (typical) |
|-------|--------|------------------------|
| Naive Bayes | TF-IDF | ~90% |
| Logistic Regression | TF-IDF | ~92% |
| Linear SVM | TF-IDF | ~92% |
| DistilBERT | Transformers | ~94%+ |

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/health` | Model status |
| POST | `/predict` | Classify one article |
| POST | `/predict/batch` | Classify up to 100 articles |
| GET | `/categories` | List categories |
| GET | `/model/info` | Model metadata |

### Example request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "The stock market surged on strong earnings reports."}'
```

## 🛠 Tech Stack

Python · Scikit-learn · Hugging Face Datasets · Transformers · MLflow · FastAPI · Streamlit · Docker · Plotly
