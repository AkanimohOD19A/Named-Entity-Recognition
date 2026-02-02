# Adaptive NER Classification System with MLOps

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![R](https://img.shields.io/badge/R-4.0+-blue.svg)](https://www.r-project.org/)
[![MLflow](https://img.shields.io/badge/MLflow-2.9+-orange.svg)](https://mlflow.org/)
[![ZenML](https://img.shields.io/badge/ZenML-0.50+-green.svg)](https://zenml.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **An intelligent transaction classification system that combines rule-based NER, machine learning, and unsupervised category discovery with full MLOps tracking and automated reporting.**

##  Overview

This project implements a production-ready Named Entity Recognition (NER) system for transaction classification that:

- **Hybrid Classification**: Combines rule-based keyword matching with ML for optimal accuracy
- **Adaptive Learning**: Automatically discovers new categories using unsupervised clustering
- **Amount-Weighted Training**: Prioritizes high-value transactions in model training
- **Full MLOps Stack**: MLflow for tracking, ZenML for orchestration
- **Bilingual Pipeline**: Seamless R ↔ Python integration via Reticulate
- **Automated Reporting**: Generate comprehensive R Markdown reports
- **Production Ready**: REST API, Docker containerization, CI/CD pipeline

### Performance Highlights

| Metric | Value |
|--------|-------|
| Classification Coverage | 91.2% |
| Average Confidence | 0.74 |
| Processing Speed | 0.8ms/transaction |
| Amount-Weighted Accuracy | 96.8% |
| Discovered Categories | 4 (from unknowns) |

---

## Table of Contents

- [Features](#-features)
- [Architecture](#-architecture)
- [Quick Start](#-quick-start)
- [Installation](#-installation)
- [Usage](#-usage)
- [Configuration](#-configuration)
- [MLOps & Monitoring](#-mlops--monitoring)
- [API Reference](#-api-reference)
- [Development](#-development)
- [Testing](#-testing)
- [Deployment](#-deployment)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)

---

## Features

### Core Capabilities

**1. Multi-Stage Classification Pipeline**
```
Raw Text → Rule-Based Filter → ML Classifier → Cluster Discovery → Human Review
```

**2. Intelligent Classification**
- **Rule-Based**: Fast keyword matching for known patterns (68.5% coverage)
- **ML-Enhanced**: Random Forest with TF-IDF for edge cases (+22.7% coverage)
- **Discovery Engine**: DBSCAN clustering finds new spending patterns

**3. Financial Intelligence**
- Amount-weighted model training
- High-value transaction prioritization
- Budget category allocation
- Expense trend analysis

**4. MLOps Integration**
- Experiment tracking with MLflow
- Model versioning and registry
- Pipeline orchestration with ZenML
- Automated retraining triggers

**5. Comprehensive Reporting**
- Interactive HTML dashboards
- Category distribution analysis
- Confidence scoring visualization
- Review queue management

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Data Sources                            │
│         (CSV, Database, API, File uploads)                  │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│              R: Data Preparation Layer                      │
│  • Text normalization  • Feature engineering                │
│  • Data validation     • Exploratory analysis               │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│         Python: NER Classification Engine                   │
│  ┌──────────────────┐  ┌──────────────────┐                 │
│  │  Rule-Based NER  │→ │  ML Classifier   │                 │
│  │  YAML Keywords   │  │  Random Forest   │                 │
│  └──────────────────┘  └──────────────────┘                 │
│              ↓                                              │
│  ┌──────────────────────────────────────────┐               │
│  │   DBSCAN Category Discovery              │               │
│  └──────────────────────────────────────────┘               │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  MLflow: Experiment Tracking & Model Registry                │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  ZenML: Pipeline Orchestration & Automation                  │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│  R Markdown: Automated Business Intelligence Reports         │
└─────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### 5-Minute Setup

```bash
# 1. Clone repository
git clone https://github.com/AkanimohOD19A/Named-Entity-Recognition
cd Named-Entity-Recognition

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate sample data
python scripts/generate_sample_data.py

# 5. Run classification pipeline
python src/python/train_model.py data/sample_transactions.csv

# 6. View results in MLflow UI
mlflow ui
# Navigate to http://localhost:5000
```

### First Classification

```python
from src.python.ner_classifier import AdaptiveNERClassifier
import pandas as pd

# Initialize classifier
classifier = AdaptiveNERClassifier()

# Classify transactions
df = pd.read_csv("data/sample_transactions.csv")
results = classifier.classify_batch(df)

# View results
print(results[['narration', 'category', 'confidence']].head())
```

**Expected Output:**
```
narration                             category         confidence
0  cvs pharmacy prescription pickup   Healthcare       0.856
1  walmart grocery shopping           Groceries        0.742
2  uber ride to downtown              Transportation   0.891
3  netflix monthly subscription       Entertainment    0.923
4  shell gas station fuel             Transportation   0.678
```

---

## Installation

### Prerequisites

- **Python 3.9+** (for ML/NLP processing)
- **R 4.0+** (for data prep and reporting)
- **Git** (version control)
- **Docker** (optional, for containerized deployment)

### Python Environment Setup

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Upgrade pip
pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt
```

**requirements.txt:**
```txt
pandas==2.1.0
numpy==1.24.0
scikit-learn==1.3.0
mlflow==2.9.0
zenml==0.50.0
pyyaml==6.0
joblib==1.3.0
fastapi==0.104.0
uvicorn==0.24.0
pytest==7.4.0
black==23.10.0
```

### R Environment Setup

```r
# Install required R packages
install.packages(c(
  "tidyverse",    # Data manipulation
  "reticulate",   # Python integration
  "knitr",        # Report generation
  "rmarkdown",    # Document formatting
  "DT",           # Interactive tables
  "plotly",       # Interactive plots
  "scales",       # Formatting helpers
  "jsonlite",     # JSON parsing
  "yaml"          # YAML parsing
))

# Configure Python for Reticulate
library(reticulate)
use_virtualenv("~/PycharmProjects/Named-Entity-Recognition/venv", required = TRUE)
```

### MLflow & ZenML Setup

```bash
# Initialize ZenML (first time only)
zenml init

# Register MLflow experiment tracker
zenml experiment-tracker register mlflow_tracker --flavor=mlflow

# Verify installation
zenml stack describe default
```

---

## Usage

### Basic Classification

#### Python

```python
from src.python.ner_classifier import AdaptiveNERClassifier
import pandas as pd

# Load classifier
classifier = AdaptiveNERClassifier(rules_path="models/keyword_rules.yaml")

# Single transaction
result = classifier.classify_single(
    text="cvs pharmacy prescription",
    amount=45.00
)
print(f"Category: {result['category']}, Confidence: {result['confidence']:.3f}")

# Batch classification
df = pd.read_csv("data/transactions.csv")
results = classifier.classify_batch(df)
results.to_csv("data/classified_results.csv", index=False)
```

#### R

```r
library(tidyverse)
source("src/R/python_integration.R")

# Classify transactions
results <- classify_transactions_r(
  data_path = "data/transactions.csv",
  output_path = "data/classified_results.csv"
)

# View summary
results %>%
  count(category, sort = TRUE) %>%
  print()
```

### Training ML Model

```bash
# Train with default settings
python src/python/train_model.py data/sample_transactions.csv

# Train with custom experiment name
python src/python/train_model.py data/transactions.csv --experiment "production-v2"
```

### Running ZenML Pipeline

```python
from src.pipelines.zenml_pipeline import ner_classification_pipeline

# Run pipeline
result = ner_classification_pipeline(
    data_path="data/sample_transactions.csv"
)

print(f"Pipeline completed. Results saved to: {result}")
```

### Generating Reports

```r
# Generate HTML report
source("src/R/generate_report.R")

generate_assessment_report(
  results_path = "data/processed/final_results.csv",
  metrics_path = "data/processed/metrics.json",
  output_file = "reports/assessment_report.html"
)

# Report will open automatically in browser
```

### Using REST API

**Start server:**
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

**Make requests:**
```bash
# Classify single transaction
curl -X POST "http://localhost:8000/classify" \
  -H "Content-Type: application/json" \
  -d '{
    "narration": "starbucks coffee purchase",
    "amount": 5.50
  }'

# Response:
{
  "narration": "starbucks coffee purchase",
  "category": "Restaurants",
  "confidence": 0.847,
  "method": "rule-based",
  "needs_review": false
}
```

---

## ⚙️ Configuration

### Keyword Rules (YAML)

Edit `models/keyword_rules.yaml` to customize categories:

```yaml
categories:
  Custom Category:
    keywords:
      - keyword1
      - keyword2
      - phrase with spaces
    weight: 1.0  # 0.5-2.0 range
    aliases: ["alt name 1", "alt name 2"]

matching:
  min_confidence: 0.3
  partial_match_penalty: 0.5
  multi_word_bonus: 1.2

unknown_threshold: 0.3  # Below this → use ML
review_threshold: 0.5   # Below this → flag for review
```

### ML Model Parameters

Edit classifier initialization in `src/python/ner_classifier.py`:

```python
self.ml_classifier = RandomForestClassifier(
    n_estimators=100,        # Number of trees
    max_depth=15,            # Maximum tree depth
    min_samples_split=10,    # Min samples to split
    class_weight='balanced', # Handle imbalanced data
    random_state=42
)

self.vectorizer = TfidfVectorizer(
    max_features=500,        # Max vocabulary size
    ngram_range=(1, 3),      # Unigrams to trigrams
    min_df=2,                # Min document frequency
    max_df=0.8               # Max document frequency
)
```

### Pipeline Settings

Configure ZenML pipeline in `src/pipelines/zenml_pipeline.py`:

```python
mlflow_settings = MLFlowExperimentTrackerSettings(
    experiment_name="NER-Classification",
    nested=True
)

@pipeline(settings={"experiment_tracker": mlflow_settings})
def ner_classification_pipeline(data_path: str):
    # Pipeline steps...
```

---

## MLOps & Monitoring

### MLflow Dashboard

```bash
# Start MLflow UI
mlflow ui --port 5000

# With remote tracking server
mlflow ui --backend-store-uri postgresql://user:pass@localhost/mlflow
```

**Features:**
- Compare experiment runs
- View model metrics and parameters
- Download model artifacts
- Model registry and staging

### Key Metrics Tracked

| Metric | Description | Target |
|--------|-------------|--------|
| `rule_based_coverage` | % classified by rules | > 60% |
| `final_coverage` | % total classified | > 90% |
| `ml_improvement` | Coverage gain from ML | > 20% |
| `avg_confidence` | Mean confidence score | > 0.70 |
| `amount_weighted_coverage` | $ coverage rate | > 95% |
| `review_required_pct` | % needing review | < 10% |
| `discovered_clusters` | New categories found | Monitor |

### Model Versioning

```python
import mlflow

# Register model
mlflow.sklearn.log_model(
    classifier,
    "ner_classifier",
    registered_model_name="TransactionNER"
)

# Promote to production
client = mlflow.tracking.MlflowClient()
client.transition_model_version_stage(
    name="TransactionNER",
    version=3,
    stage="Production"
)

# Load production model
model = mlflow.sklearn.load_model("models:/TransactionNER/Production")
```

### Monitoring & Alerts

**Setup Prometheus metrics:**

```python
# src/api/main.py
from prometheus_client import Counter, Histogram

# Metrics
classifications_total = Counter('classifications_total', 'Total classifications')
confidence_score = Histogram('confidence_score', 'Classification confidence')
unknown_rate = Gauge('unknown_rate', 'Rate of unknown classifications')

@app.post("/classify")
async def classify(transaction: Transaction):
    result = classifier.classify_single(transaction.narration, transaction.amount)
    
    # Update metrics
    classifications_total.inc()
    confidence_score.observe(result['confidence'])
    
    return result
```

---

## 🔌 API Reference

### REST API Endpoints

#### POST `/classify`

Classify a single transaction.

**Request:**
```json
{
  "narration": "cvs pharmacy prescription",
  "amount": 45.00
}
```

**Response:**
```json
{
  "narration": "cvs pharmacy prescription",
  "category": "Healthcare",
  "confidence": 0.856,
  "method": "rule-based",
  "keywords_matched": ["cvs", "pharmacy", "prescription"],
  "needs_review": false
}
```

#### POST `/classify_batch`

Classify multiple transactions.

**Request:**
```json
[
  {"narration": "walmart groceries", "amount": 125.50},
  {"narration": "uber ride", "amount": 28.00}
]
```

**Response:**
```json
[
  {
    "narration": "walmart groceries",
    "category": "Groceries",
    "confidence": 0.742,
    ...
  },
  {
    "narration": "uber ride",
    "category": "Transportation",
    "confidence": 0.891,
    ...
  }
]
```

#### GET `/health`

Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "version": "1.0.0"
}
```

### Python API

```python
from src.python.ner_classifier import AdaptiveNERClassifier

# Initialize
classifier = AdaptiveNERClassifier(rules_path="models/keyword_rules.yaml")

# Classify
result = classifier.classify_single(text="narration", amount=100.0)
# Returns: Dict with category, confidence, method, etc.

results_df = classifier.classify_batch(dataframe)
# Returns: pandas DataFrame with classifications

# Get statistics
stats = classifier.get_stats()
# Returns: Dict with classification method breakdown

# Save/Load
classifier.save_model("path/to/model.pkl")
loaded = AdaptiveNERClassifier.load_model("path/to/model.pkl")
```

### R API

```r
library(reticulate)
source("src/R/python_integration.R")

# Classify from R
results <- classify_transactions_r(
  data_path = "data/transactions.csv"
)

# Single transaction
result <- classify_single_r(
  classifier = classifier,
  narration = "walmart groceries",
  amount = 125.50
)
```

---

## Development

### Project Structure

```
Local_NER/
├── data/                          # Data files
│   ├── raw/                       # Original data
│   ├── processed/                 # Processed outputs
│   └── sample_transactions.csv    # Sample data
│
├── models/                        # Model artifacts
│   ├── keyword_rules.yaml         # Category definitions
│   └── ner_classifier.pkl         # Trained model
│
├── src/                           # Source code
│   ├── python/                    # Python modules
│   │   ├── ner_classifier.py      # Main classifier
│   │   ├── category_discovery.py # Clustering
│   │   ├── train_model.py         # Training script
│   │   └── feature_engineering.py # Features
│   │
│   ├── R/                         # R scripts
│   │   ├── data_prep.R            # Data preparation
│   │   ├── python_integration.R   # R↔Python bridge
│   │   └── generate_report.R      # Report generation
│   │
│   ├── pipelines/                 # Orchestration
│   │   └── zenml_pipeline.py      # ZenML pipeline
│   │
│   └── api/                       # REST API
│       ├── main.py                # FastAPI app
│       └── models.py              # Pydantic models
│
├── reports/                       # Reports
│   ├── assessment_report.Rmd      # R Markdown template
│   └── assessment_report.html     # Generated report
│
├── tests/                         # Unit tests
│   ├── test_classifier.py
│   ├── test_discovery.py
│   └── test_pipeline.py
│
├── scripts/                       # Utility scripts
│   ├── generate_sample_data.py
│   └── evaluate_model.py
│
├── mlruns/                        # MLflow tracking
├── requirements.txt               # Python dependencies
├── Dockerfile                     # Container definition
└── README.md                      # This file
```

### Adding a New Category

**1. Update keyword rules:**
```yaml
# models/keyword_rules.yaml
New Category:
  keywords: [keyword1, keyword2]
  weight: 1.0
  aliases: ["alt name"]
```

**2. Retrain model:**
```bash
python src/python/train_model.py data/transactions.csv
```

**3. Test:**
```python
result = classifier.classify_single("text with keyword1", 100)
assert result['category'] == 'New Category'
```

### Code Style

```bash
# Format code
black src/

# Lint
pylint src/python/

# Type checking
mypy src/python/
```

---

## Testing

### Run All Tests

```bash
# Python tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src/python --cov-report=html

# Specific test file
pytest tests/test_classifier.py -v
```

### Example Tests

```python
# tests/test_classifier.py
def test_healthcare_classification(classifier):
    result = classifier.classify_single("cvs pharmacy", 45.00)
    assert result['category'] == 'Healthcare'
    assert result['confidence'] > 0.7

def test_amount_weighted_training(classifier, sample_data):
    # High-value transactions should have more influence
    classifier.train(sample_data)
    # Verify model performance on high-value subset
    assert classifier.score(high_value_test) > 0.9
```

### Test Coverage Targets

- Unit tests: > 80%
- Integration tests: > 60%
- End-to-end tests: Critical paths

---

## 🚢 Deployment

### Docker Deployment

**Build image:**
```bash
docker build -t ner-api:latest .
```

**Run container:**
```bash
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  ner-api:latest
```

**Docker Compose:**
```yaml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
      - ./data:/app/data
    environment:
      - MLFLOW_TRACKING_URI=http://mlflow:5000
  
  mlflow:
    image: ghcr.io/mlflow/mlflow:v2.9.0
    ports:
      - "5000:5000"
    command: mlflow server --host 0.0.0.0 --port 5000
```

### Kubernetes Deployment

```yaml
# k8s/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ner-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: ner-api
  template:
    metadata:
      labels:
        app: ner-api
    spec:
      containers:
      - name: ner-api
        image: myregistry/ner-api:v1.0
        ports:
        - containerPort: 8000
        resources:
          requests:
            memory: "512Mi"
            cpu: "500m"
          limits:
            memory: "1Gi"
            cpu: "1000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
---
apiVersion: v1
kind: Service
metadata:
  name: ner-api-service
spec:
  selector:
    app: ner-api
  ports:
  - port: 80
    targetPort: 8000
  type: LoadBalancer
```

**Deploy:**
```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml

# Check status
kubectl get pods
kubectl logs -f deployment/ner-api
```

---

## Troubleshooting

### Common Issues

#### Issue: MLflow database locked

**Error:**
```
sqlite3.OperationalError: database is locked
```

**Solution:**
```bash
# Use PostgreSQL instead of SQLite
export MLFLOW_TRACKING_URI=postgresql://user:pass@localhost/mlflow
mlflow server --backend-store-uri postgresql://user:pass@localhost/mlflow
```

#### Issue: R can't find Python

**Error:**
```
Error: Python shared library not found
```

**Solution:**
```r
# Explicitly set Python path in R
library(reticulate)
use_python("/path/to/venv/bin/python", required = TRUE)
py_config()  # Verify configuration
```

#### Issue: Out of memory during training

**Error:**
```
MemoryError: Unable to allocate array
```

**Solution:**
```python
# Reduce feature dimensions
vectorizer = TfidfVectorizer(max_features=200)  # Down from 500

# Or process in batches
for batch in np.array_split(df, 10):
    classifier.train(batch)
```

#### Issue: ZenML pipeline fails

**Error:**
```
zenml.exceptions.StackComponentNotFound
```

**Solution:**
```bash
# Reset ZenML
zenml clean

# Reinitialize
zenml init
zenml stack set default
```

### Debug Mode

```python
# Enable debug logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Verbose classifier
classifier = AdaptiveNERClassifier(verbose=True)
```

### Getting Help

1. Check the [documentation](docs/)
2. Search [existing issues](https://github.com/AkanimohOD19A/Named-Entity-Recognition/issues)
3. Create a [new issue](https://github.com/AkanimohOD19A/Named-Entity-Recognition/issues/new)

[//]: # (4. Join our [Discord community]&#40;https://discord.gg/your-invite&#41;)

---

## 🤝 Contributing

We welcome contributions! Here's how to get started:

### Development Setup

```bash
# Fork and clone
git clone https://github.com/AkanimohOD19A/Named-Entity-Recognition
cd Named-Entity-Recognition

# Create branch
git checkout -b feature/your-feature-name

# Make changes and test
pytest tests/

# Commit with conventional commits
git commit -m "feat: add new category discovery algorithm"

# Push and create PR
git push origin feature/your-feature-name
```

### Contribution Guidelines

1. **Code Style**: Follow PEP 8 for Python, tidyverse style for R
2. **Tests**: Add tests for new features
3. **Documentation**: Update README and docstrings
4. **Commits**: Use conventional commit messages
5. **PR**: Provide clear description and link to issue

### Areas for Contribution

- 🐛 Bug fixes
- ✨ New features (see [issues](https://github.com/AkanimohOD19A/Named-Entity-Recognition/labels/enhancement))
- 📝 Documentation improvements
- 🧪 Additional test coverage
- 🌍 Internationalization
- 🎨 UI/UX improvements for reports

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2026 Your Name

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Acknowledgments

- **MLflow Team** - Excellent experiment tracking platform
- **ZenML Team** - Making MLOps accessible
- **scikit-learn Contributors** - Industry-standard ML library
- **R Community** - Statistical computing excellence
- **Our Contributors** - Thank you for your contributions!

---

## Contact

- **Author**: Akan Daniel
- **Email**: danielamahtoday@gmail.com
- **GitHub**: [@AkanimohOD19A](https://github.com/AkanimohOD19A)
- **LinkedIn**: [Daniel AMAH](https://www.linkedin.com/in/daniel-amah-2559a4159/)

---

## Roadmap

### Version 1.1 (Next Release)
- [ ] Active learning for intelligent labeling
- [ ] Multi-label classification support
- [ ] Enhanced merchant database integration
- [ ] Real-time streaming with Kafka

### Version 2.0 (Future)
- [ ] Deep learning with BERT/transformers
- [ ] Hierarchical category taxonomy
- [ ] Multi-language support
- [ ] Advanced explainability (SHAP)

### Long Term
- [ ] Cloud deployment templates (AWS, GCP, Azure)
- [ ] Federated learning for privacy
- [ ] Time-series forecasting integration
- [ ] Graph-based entity resolution

---

## Additional Resources

- [Full Documentation](docs/)
- [API Reference](docs/api.md)
- [Tutorial Videos](https://youtube.com/playlist)
- [Blog Post](blog-post.md) - Detailed technical writeup
- [Example Notebooks](notebooks/)

---

## ⭐ Star History

If you find this project helpful, please consider giving it a star!

[![Star History Chart](https://api.star-history.com/svg?repos=AkanimohOD19A/Named-Entity-Recognition&type=Date)](https://star-history.com/#AkanimohOD19A/Local_NER&Date)

---

<div align="center">

**Built with ❤️ using Python, R, MLflow, and ZenML**

[Report Bug](https://github.com/AkanimohOD19A/Named-Entity-Recognition/issues) · 
[Request Feature](https://github.com/AkanimohOD19A/Named-Entity-Recognition/issues) · 
[Documentation](docs/)

</div>