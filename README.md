An end-to-end Machine Learning project for detecting fraudulent credit card transactions using supervised learning algorithms and advanced data preprocessing techniques.

This project demonstrates a complete ML workflow including:
- Exploratory Data Analysis (EDA)
- Data preprocessing
- Handling imbalanced datasets
- Model training and evaluation
- Hyperparameter tuning
- Model comparison
- Interactive Streamlit frontend deployment

---

# Project Overview

Credit card fraud detection is a highly imbalanced binary classification problem where fraudulent transactions represent only a tiny fraction of total transactions.

The objective of this project is to build an efficient fraud detection system capable of identifying suspicious transactions while minimizing false positives.

The project compares multiple machine learning algorithms and evaluates them using industry-relevant performance metrics such as:
- Precision
- Recall
- F1-Score
- ROC-AUC Score

---

# Features

✅ Comprehensive Exploratory Data Analysis (EDA)  
✅ Data preprocessing and feature scaling  
✅ Handling highly imbalanced data using SMOTE  
✅ Multiple ML model training and comparison  
✅ Hyperparameter tuning using GridSearchCV  
✅ Model evaluation using advanced metrics  
✅ Interactive Streamlit frontend  
✅ Modular and production-style project structure  
✅ Model saving and loading using Joblib  
✅ Visual analytics and performance plots  

---

# Machine Learning Models Used

| Model | Purpose |
|---|---|
| Logistic Regression | Baseline classification model |
| Random Forest Classifier | Ensemble learning |
| XGBoost Classifier | Gradient boosting for optimized performance |

---

# Dataset

Dataset used:
- Credit Card Fraud Detection Dataset

Source:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

### Dataset Characteristics
- 284,807 transactions
- 31 features
- Highly imbalanced dataset
- Fraudulent transactions: 0.17%

---

# Tech Stack

## Programming Language
- Python

## Libraries & Frameworks
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Streamlit
- Joblib

---

# 📂 Project Structure

End-to-End-Credit-Card-Fraud-Detection-and-Analytics-System/
│
├── app/
│   └── app.py|
├── notebooks/
│   └── EDA.ipynb
│
├── outputs/
│   ├── metrics/
│   └── plots/
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
│
├── config.py
├── main.py
├── requirements.txt
└── README.md

### Key Learnings

This project demonstrates:

Real-world ML workflow
Handling imbalanced datasets
Model optimization
Feature engineering
End-to-end deployment pipeline
Production-style project structuring


### Future Improvements

Real-time fraud detection API
Docker containerization
Cloud deployment (AWS/GCP/Azure)
MLflow experiment tracking
Deep learning-based fraud detection
Real-time transaction streaming

Author
Krrish Kalra

Machine Learning | Data Science | AI Enthusiast

GitHub:
https://github.com/Krrishkalra
