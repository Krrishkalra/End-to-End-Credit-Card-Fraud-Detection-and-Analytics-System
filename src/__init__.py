"""
Credit Card Fraud Detection System

A comprehensive machine learning project for detecting fraudulent credit card transactions.

Modules:
    - utils: Utility functions for data loading, model saving, etc.
    - preprocessing: Data preprocessing and feature engineering
    - train: Model training with hyperparameter tuning
    - evaluate: Model evaluation and metrics calculation
    - predict: Prediction pipeline for inference
"""

__version__ = "1.0.0"
__author__ = "ML Engineer"
__description__ = "Credit Card Fraud Detection System"

from src.utils import load_data, save_model, load_model
from src.preprocessing import DataPreprocessor
from src.train import ModelTrainer
from src.evaluate import ModelEvaluator
from src.predict import PredictionPipeline, BatchPredictor

__all__ = [
    'load_data',
    'save_model',
    'load_model',
    'DataPreprocessor',
    'ModelTrainer',
    'ModelEvaluator',
    'PredictionPipeline',
    'BatchPredictor'
]
