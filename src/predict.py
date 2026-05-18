"""
Prediction pipeline for fraud detection.

This module handles:
- Loading trained models
- Making predictions on new data
- Calculating fraud probabilities
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
import joblib


class PredictionPipeline:
    """
    Pipeline for making fraud detection predictions.
    
    Handles:
    - Model loading
    - Feature preprocessing
    - Prediction making
    - Probability calculation
    """
    
    def __init__(self, model_path: str = None, scaler_path: str = None):
        """
        Initialize prediction pipeline.
        
        Args:
            model_path (str): Path to trained model
            scaler_path (str): Path to fitted scaler
        """
        self.model = None
        self.scaler = None
        
        if model_path:
            self.load_model(model_path)
        if scaler_path:
            self.load_scaler(scaler_path)
    
    def load_model(self, model_path: str) -> None:
        """
        Load trained model from file.
        
        Args:
            model_path (str): Path to model file
        """
        try:
            self.model = joblib.load(model_path)
            print(f"✓ Model loaded: {model_path}")
        except Exception as e:
            raise Exception(f"Error loading model: {str(e)}")
    
    def load_scaler(self, scaler_path: str) -> None:
        """
        Load fitted scaler from file.
        
        Args:
            scaler_path (str): Path to scaler file
        """
        try:
            self.scaler = joblib.load(scaler_path)
            print(f"✓ Scaler loaded: {scaler_path}")
        except Exception as e:
            raise Exception(f"Error loading scaler: {str(e)}")
    
    def preprocess_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess features for prediction.
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            pd.DataFrame: Preprocessed features
        """
        if self.scaler is None:
            raise Exception("Scaler not loaded. Call load_scaler() first.")
        
        X_scaled = self.scaler.transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        
        return X_scaled
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make fraud predictions.
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            np.ndarray: Predicted labels (0: Normal, 1: Fraud)
        """
        if self.model is None:
            raise Exception("Model not loaded. Call load_model() first.")
        
        X_processed = self.preprocess_features(X)
        predictions = self.model.predict(X_processed)
        
        return predictions
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get fraud probability predictions.
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            np.ndarray: Probability of fraud (class 1)
        """
        if self.model is None:
            raise Exception("Model not loaded. Call load_model() first.")
        
        X_processed = self.preprocess_features(X)
        
        # Check if model has predict_proba method
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(X_processed)
            return probabilities[:, 1]  # Return probability of class 1 (fraud)
        else:
            # For models without predict_proba, use decision_function
            return self.model.decision_function(X_processed)
    
    def predict_with_confidence(self, X: pd.DataFrame) -> Dict[str, Any]:
        """
        Make predictions with confidence scores.
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            Dict: Dictionary containing predictions and probabilities
        """
        predictions = self.predict(X)
        probabilities = self.predict_proba(X)
        
        results = {
            'predictions': predictions,
            'probabilities': probabilities,
            'confidence': np.max([1 - probabilities, probabilities], axis=0)
        }
        
        return results
    
    def predict_single(self, features: Dict[str, float]) -> Tuple[int, float]:
        """
        Make prediction for a single transaction.
        
        Args:
            features (Dict): Dictionary of feature values
            
        Returns:
            Tuple: (prediction, probability)
        """
        X = pd.DataFrame([features])
        
        prediction = self.predict(X)[0]
        probability = self.predict_proba(X)[0]
        
        return int(prediction), float(probability)
    
    def get_prediction_explanation(self, prediction: int, probability: float) -> str:
        """
        Get human-readable explanation of prediction.
        
        Args:
            prediction (int): Predicted label (0 or 1)
            probability (float): Fraud probability
            
        Returns:
            str: Explanation text
        """
        if prediction == 1:
            return f"🚨 FRAUDULENT TRANSACTION (Fraud Probability: {probability*100:.2f}%)"
        else:
            return f"✓ NORMAL TRANSACTION (Fraud Probability: {probability*100:.2f}%)"


class BatchPredictor:
    """
    Make predictions on batch of transactions.
    """
    
    def __init__(self, pipeline: PredictionPipeline):
        """
        Initialize batch predictor.
        
        Args:
            pipeline (PredictionPipeline): Prediction pipeline
        """
        self.pipeline = pipeline
    
    def predict_batch(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Predict on batch of transactions.
        
        Args:
            data (pd.DataFrame): Batch of transactions with features
            
        Returns:
            pd.DataFrame: Original data with predictions and probabilities
        """
        predictions = self.pipeline.predict(data)
        probabilities = self.pipeline.predict_proba(data)
        
        result = data.copy()
        result['Predicted_Class'] = predictions
        result['Fraud_Probability'] = probabilities
        result['Prediction'] = result['Predicted_Class'].apply(
            lambda x: 'Fraud' if x == 1 else 'Normal'
        )
        
        return result
    
    def get_fraud_summary(self, predictions_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get summary statistics of fraud predictions.
        
        Args:
            predictions_df (pd.DataFrame): Predictions dataframe
            
        Returns:
            Dict: Summary statistics
        """
        total_transactions = len(predictions_df)
        fraud_count = (predictions_df['Predicted_Class'] == 1).sum()
        normal_count = (predictions_df['Predicted_Class'] == 0).sum()
        
        fraud_percentage = (fraud_count / total_transactions) * 100
        avg_fraud_probability = predictions_df['Fraud_Probability'].mean()
        
        return {
            'Total_Transactions': total_transactions,
            'Fraudulent_Transactions': fraud_count,
            'Normal_Transactions': normal_count,
            'Fraud_Percentage': fraud_percentage,
            'Average_Fraud_Probability': avg_fraud_probability
        }
