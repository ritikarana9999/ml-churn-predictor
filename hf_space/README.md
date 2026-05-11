---
title: Customer Churn Predictor
emoji: 📉
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.35.0
app_file: app_hf.py
pinned: true
license: mit
short_description: End-to-end ML pipeline — XGBoost · FastAPI · MLflow · Docker
---

# 📉 Customer Churn Predictor

**Production-ready end-to-end ML pipeline** built as a portfolio project.

| Layer | Stack |
|---|---|
| Model | XGBoost · Random Forest · Gradient Boosting · Logistic Regression |
| Tracking | MLflow experiment tracking |
| API | FastAPI + Pydantic |
| Frontend | Streamlit |
| Infra | Docker · Docker Compose · GitHub Actions |

## 🚀 How it works
1. On first load, the app trains 4 models on synthetic customer churn data and selects the best one
2. Fill in customer features in the sidebar
3. Click **Predict Churn** — get a probability score and confidence band instantly

## 🔗 Full source code
[GitHub: ml-churn-predictor](https://github.com/YOUR_USERNAME/ml-churn-predictor)
