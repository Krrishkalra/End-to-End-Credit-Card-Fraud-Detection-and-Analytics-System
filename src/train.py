"""
Model training with hyperparameter tuning.

This module handles:
- Training multiple ML models
- Hyperparameter tuning with GridSearchCV
- Cross-validation
- Model comparison
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from typing import Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    Trains and tunes multiple ML models for fraud detection.
    
    Supports:
    - Logistic Regression
    - Support Vector Machine (SVM)
    - Random Forest
    - XGBoost
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize trainer.
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.trained_models = {}
        self.best_models = {}
    
    def train_logistic_regression(self, X_train: pd.DataFrame, y_train: pd.Series, 
                                 tune_hyperparameters: bool = True) -> Tuple[LogisticRegression, Dict]:
        """
        Train Logistic Regression model.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            tune_hyperparameters (bool): Whether to tune hyperparameters
            
        Returns:
            Tuple of (trained_model, best_params)
        """
        print("\n" + "="*60)
        print("TRAINING LOGISTIC REGRESSION")
        print("="*60)
        
        if tune_hyperparameters:
            param_grid = {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
                'penalty': ['l2'],
                'solver': ['lbfgs']
            }
            
            lr = LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                class_weight='balanced'
            )
            
            grid_search = GridSearchCV(
                lr, param_grid, cv=5, scoring='roc_auc', n_jobs=-1
            )
            grid_search.fit(X_train, y_train)
            
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            best_score = grid_search.best_score_
            
            print(f"✓ Best parameters: {best_params}")
            print(f"✓ Best CV ROC-AUC score: {best_score:.4f}")
        else:
            best_model = LogisticRegression(
                random_state=self.random_state,
                max_iter=1000,
                class_weight='balanced'
            )
            best_model.fit(X_train, y_train)
            best_params = best_model.get_params()
            print("✓ Model trained without hyperparameter tuning")
        
        self.trained_models['Logistic Regression'] = best_model
        self.best_models['Logistic Regression'] = best_params
        
        return best_model, best_params
    
    '''
    def train_svm(self, X_train: pd.DataFrame, y_train: pd.Series,
                 tune_hyperparameters: bool = True) -> Tuple[SVC, Dict]:
        """
        Train Support Vector Machine model.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            tune_hyperparameters (bool): Whether to tune hyperparameters
            
        Returns:
            Tuple of (trained_model, best_params)
        """
        print("\n" + "="*60)
        print("TRAINING SUPPORT VECTOR MACHINE (SVM)")
        print("="*60)
        
        if tune_hyperparameters:
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            }
            
            svm = SVC(
                random_state=self.random_state,
                class_weight='balanced',
                probability=True
            )
            
            grid_search = GridSearchCV(
                svm, param_grid, cv=5, scoring='roc_auc', n_jobs=-1
            )
            grid_search.fit(X_train, y_train)
            
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            best_score = grid_search.best_score_
            
            print(f"✓ Best parameters: {best_params}")
            print(f"✓ Best CV ROC-AUC score: {best_score:.4f}")
        else:
            best_model = SVC(
                random_state=self.random_state,
                class_weight='balanced',
                probability=True
            )
            best_model.fit(X_train, y_train)
            best_params = best_model.get_params()
            print("✓ Model trained without hyperparameter tuning")
        
        self.trained_models['SVM'] = best_model
        self.best_models['SVM'] = best_params
        
        return best_model, best_params
    '''
    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series,
                           tune_hyperparameters: bool = True) -> Tuple[RandomForestClassifier, Dict]:
        """
        Train Random Forest model.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            tune_hyperparameters (bool): Whether to tune hyperparameters
            
        Returns:
            Tuple of (trained_model, best_params)
        """
        print("\n" + "="*60)
        print("TRAINING RANDOM FOREST")
        print("="*60)
        
        if tune_hyperparameters:
            param_grid = {
                'n_estimators': [100],
                'max_depth': [20, None],
                'min_samples_split': [5],
                'min_samples_leaf': [2]
            }
            
            rf = RandomForestClassifier(
                random_state=self.random_state,
                class_weight='balanced',
                n_jobs=-1
            )
            
            grid_search = GridSearchCV(
                rf, param_grid, cv=5, scoring='roc_auc', n_jobs=-1
            )
            grid_search.fit(X_train, y_train)
            
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            best_score = grid_search.best_score_
            
            print(f"✓ Best parameters: {best_params}")
            print(f"✓ Best CV ROC-AUC score: {best_score:.4f}")
        else:
            best_model = RandomForestClassifier(
                random_state=self.random_state,
                class_weight='balanced',
                n_jobs=-1
            )
            best_model.fit(X_train, y_train)
            best_params = best_model.get_params()
            print("✓ Model trained without hyperparameter tuning")
        
        self.trained_models['Random Forest'] = best_model
        self.best_models['Random Forest'] = best_params
        
        return best_model, best_params
    
    def train_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series,
                     tune_hyperparameters: bool = True) -> Tuple[XGBClassifier, Dict]:
        """
        Train XGBoost model.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            tune_hyperparameters (bool): Whether to tune hyperparameters
            
        Returns:
            Tuple of (trained_model, best_params)
        """
        print("\n" + "="*60)
        print("TRAINING XGBOOST")
        print("="*60)
        
        if tune_hyperparameters:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7, 9],
                'learning_rate': [0.01, 0.1, 0.3],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0]
            }
            
            xgb = XGBClassifier(
                random_state=self.random_state,
                scale_pos_weight=len(y_train[y_train == 0]) / len(y_train[y_train == 1]),
                n_jobs=-1,
                eval_metric='logloss'
            )
            
            grid_search = GridSearchCV(
                xgb, param_grid, cv=5, scoring='roc_auc', n_jobs=-1
            )
            grid_search.fit(X_train, y_train)
            
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            best_score = grid_search.best_score_
            
            print(f"✓ Best parameters: {best_params}")
            print(f"✓ Best CV ROC-AUC score: {best_score:.4f}")
        else:
            best_model = XGBClassifier(
                random_state=self.random_state,
                scale_pos_weight=len(y_train[y_train == 0]) / len(y_train[y_train == 1]),
                n_jobs=-1,
                eval_metric='logloss'
            )
            best_model.fit(X_train, y_train)
            best_params = best_model.get_params()
            print("✓ Model trained without hyperparameter tuning")
        
        self.trained_models['XGBoost'] = best_model
        self.best_models['XGBoost'] = best_params
        
        return best_model, best_params
    
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        tune_hyperparameters: bool = True) -> Dict[str, Any]:
        """
        Train all models.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            tune_hyperparameters (bool): Whether to tune hyperparameters
            
        Returns:
            Dict: Dictionary of trained models
        """
        print("\n" + "="*80)
        print("TRAINING ALL MODELS")
        print("="*80)
        
        self.train_logistic_regression(X_train, y_train, tune_hyperparameters)
        ''' self.train_svm(X_train, y_train, tune_hyperparameters)'''
        self.train_random_forest(X_train, y_train, tune_hyperparameters)
        self.train_xgboost(X_train, y_train, tune_hyperparameters)
        
        print("\n" + "="*80)
        print("✓ ALL MODELS TRAINED SUCCESSFULLY")
        print("="*80 + "\n")
        
        return self.trained_models
    
    def get_trained_models(self) -> Dict[str, Any]:
        """
        Get all trained models.
        
        Returns:
            Dict: Dictionary of trained models
        """
        return self.trained_models
