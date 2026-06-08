# 💳 Credit Risk Prediction System
> Production ML Pipeline · Portfolio Project · End-to-End ML Engineering

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-latest-orange.svg)](https://xgboost.readthedocs.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-latest-green.svg)](https://fastapi.tiangolo.com)
[![MLflow](https://img.shields.io/badge/MLflow-tracking-blue.svg)](https://mlflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📌 Overview

A fully automated, monitored, and deployed credit risk prediction system that predicts whether a loan applicant will default. Built to mirror a real production ML pipeline — not just a model.

**Dataset:** [Give Me Some Credit](https://www.kaggle.com/competitions/GiveMeSomeCredit) · 150K applicants · 10 features · Binary target (`SeriousDlqin2yrs`)

**Target roles this project demonstrates:** Data Science · Data Engineering · ML Engineering

---

## 🎯 Problem Statement

Given historical financial behavior of loan applicants, predict the probability of serious delinquency (90+ days past due) within 2 years. The focus is not just model accuracy — it's a **production-grade system** with experiment tracking, automated pipelines, an API serving layer, drift monitoring, and Docker deployment.

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | Kaggle — Give Me Some Credit |
| Rows | 150,000 |
| Features | 10 numeric |
| Target | `SeriousDlqin2yrs` (binary) |
| Class Imbalance | ~6.7% default rate |
| Missing Values | ~8% |

---

## 🏗️ Architecture

```
Raw CSV
   │
   ▼
┌─────────────────┐
│  Preprocessing  │  Clean · Impute · Outlier Capping
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│Feature Engineering│ DTI Ratio · Utilization · Age Buckets · Interaction Features
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  SMOTE + Split  │  70/15/15 Train/Val/Test · Imbalance Correction (train only)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   XGBoost Model │  Optuna Tuning · AUC-ROC · SHAP Explainability
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  MLflow Tracking│  Log Params · Metrics · Artifacts · Model Registry
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  FastAPI Server │  POST /predict → Default Probability + SHAP Scores
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Streamlit UI   │  Interactive Demo · Probability Gauge · SHAP Chart
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Drift Monitoring│  Evidently AI · Auto HTML Reports · Distribution Alerts
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Docker Compose │  Airflow + FastAPI + MLflow + Streamlit · Cloud Deploy
└─────────────────┘
```

---

## 🔧 Tech Stack

| Category | Tools |
|---|---|
| Data & Modeling | Pandas · Scikit-learn · XGBoost · LightGBM · SHAP |
| Imbalanced Data | imbalanced-learn (SMOTE) |
| Hyperparameter Tuning | Optuna |
| Experiment Tracking | MLflow |
| Orchestration | Apache Airflow |
| API Serving | FastAPI · Pydantic |
| UI | Streamlit |
| Monitoring | Evidently AI |
| Containerization | Docker · Docker Compose |
| Deployment | Render / Railway / GCP Cloud Run |

---

## 📁 Project Structure

```
credit-risk-prediction/
├── data/
├── models/
├── notebooks/
│   ├── EDA.ipynb
│   ├── preprocessing.ipynb
├── src/
│   ├── preprocessing.py
│   ├── baseline_model.py
│   ├── main_model.py
├── dags/
│   └── credit_risk_dag.py  # End-to-end pipeline DAG
├── mlruns/                     # MLflow tracking artifacts
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Docker & Docker Compose
- [Give Me Some Credit dataset](https://www.kaggle.com/competitions/GiveMeSomeCredit/data) downloaded to `data/raw/`

### Installation

```bash
# Clone the repo
git clone https://github.com/your-username/credit-risk-prediction.git
cd credit-risk-prediction

# Install dependencies
pip install -r requirements.txt
```

### Running with Docker

```bash
# Start all services: Airflow + FastAPI + MLflow + Streamlit
docker-compose up --build
```

Services will be available at:
- **FastAPI:** `http://localhost:8000/docs`
- **Streamlit UI:** `http://localhost:8501`
- **MLflow UI:** `http://localhost:5000`
- **Airflow:** `http://localhost:8080`

### Running Locally (without Docker)

```bash
# 1. Preprocess & engineer features
python src/preprocessing/clean.py
python src/preprocessing/features.py

# 2. Train & tune the model
python src/modeling/train.py

# 3. Start the API
uvicorn src.serving.api:app --reload

# 4. Launch the Streamlit UI
streamlit run streamlit_app/app.py
```

---

## 📈 Model Performance

| Model | AUC-ROC |
|---|---|
| Logistic Regression (baseline) | ~0.848 |
| XGBoost (tuned) | ~0.854 |

> **Note:** The modest gap over baseline reflects the information ceiling of this 10-feature dataset — not a tuning limitation. This mirrors real-world credit risk modeling where feature engineering matters more than model complexity.

---

## 🔍 Key ML Engineering Decisions

**Why SMOTE only on training data?**
Applying SMOTE to validation/test data would cause data leakage. Resampling is exclusively a training-time correction — the model must be evaluated on the true class distribution it will encounter in production.

**Why Optuna over GridSearchCV?**
Optuna's Bayesian optimization explores the hyperparameter space far more efficiently than exhaustive grid search, especially for XGBoost's large parameter space.

**Why not use `scale_pos_weight` alongside SMOTE?**
Using both simultaneously double-corrects for class imbalance. One mechanism is chosen — SMOTE at the data level — and `scale_pos_weight` is not applied.

**Why no RobustScaler on XGBoost inputs?**
Tree-based models are scale-invariant. Scaling adds no benefit and introduces unnecessary complexity.

---

## 🌐 API Usage

```bash
# Predict default probability for an applicant
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "RevolvingUtilizationOfUnsecuredLines": 0.5,
    "age": 45,
    "NumberOfTime30-59DaysPastDueNotWorse": 0,
    "DebtRatio": 0.3,
    "MonthlyIncome": 5000,
    "NumberOfOpenCreditLinesAndLoans": 8,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 2
  }'
```

**Response:**
```json
{
  "default_probability": 0.12,
  "risk_tier": "Low",
  "shap_values": {
    "RevolvingUtilizationOfUnsecuredLines": 0.045,
    "DebtRatio": 0.023,
    ...
  }
}
```

---

## 📉 Drift Monitoring

Evidently AI is used to detect feature distribution shifts between the training data and incoming requests. An HTML drift report is auto-generated whenever new prediction batches arrive, alerting the pipeline when distributions shift significantly.

---

## ⚙️ Airflow DAG

The end-to-end pipeline is orchestrated with Airflow:

```
ingest_data → preprocess → train_model → evaluate → register (MLflow)
```

Each stage is a separate task, enabling partial re-runs, retries, and logging at every step.

---

## 📋 Roadmap

- [x] Data preprocessing & EDA
- [x] Feature engineering
- [x] XGBoost baseline + Optuna tuning
- [x] MLflow experiment tracking integration
- [ ] FastAPI serving layer
- [ ] SHAP explainability endpoint
- [ ] Streamlit UI
- [x] Airflow DAG orchestration
- [ ] Evidently drift monitoring
- [ ] Docker Compose packaging
- [ ] Cloud deployment

---

## 🤝 Contributing

This is a portfolio project, but feedback and suggestions are welcome. Feel free to open an issue or submit a PR.

---

