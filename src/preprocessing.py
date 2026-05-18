"""
Data preprocessing and feature engineering pipeline.

This module handles:
- Train-test split
- Feature scaling
- Data balancing (SMOTE, undersampling)
- Feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from typing import Tuple


class DataPreprocessor:
    """
    Handles all data preprocessing operations.
    
    This class provides methods for:
    - Splitting data into train and test sets
    - Scaling features
    - Handling imbalanced data with SMOTE and undersampling
    """
    
    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        """
        Initialize the preprocessor.
        
        Args:
            test_size (float): Proportion of test data (default: 0.2)
            random_state (int): Random seed for reproducibility
        """
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        
    def split_data(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into train and test sets.
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series): Target variable
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )
        
        print(f"✓ Data split complete:")
        print(f"  Training set: {X_train.shape[0]} samples")
        print(f"  Test set: {X_test.shape[0]} samples")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Scale features using StandardScaler.
        
        Args:
            X_train (pd.DataFrame): Training features
            X_test (pd.DataFrame): Test features
            
        Returns:
            Tuple of (X_train_scaled, X_test_scaled)
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrame to preserve column names
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
        
        print("✓ Features scaled using StandardScaler")
        
        return X_train_scaled, X_test_scaled
    
    def balance_data_smote(self, X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Balance imbalanced data using SMOTE.
        
        SMOTE (Synthetic Minority Over-sampling Technique) generates synthetic
        samples of the minority class to balance the dataset.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            
        Returns:
            Tuple of (X_train_balanced, y_train_balanced)
        """
        smote = SMOTE(random_state=self.random_state)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
        
        X_train_balanced = pd.DataFrame(X_train_balanced, columns=X_train.columns)
        y_train_balanced = pd.Series(y_train_balanced)
        
        print(f"✓ SMOTE Applied:")
        print(f"  Original distribution - Normal: {(y_train == 0).sum()}, Fraud: {(y_train == 1).sum()}")
        print(f"  Balanced distribution - Normal: {(y_train_balanced == 0).sum()}, Fraud: {(y_train_balanced == 1).sum()}")
        
        return X_train_balanced, y_train_balanced
    
    def balance_data_undersample(self, X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Balance imbalanced data using random undersampling.
        
        Removes samples from the majority class to balance the dataset.
        
        Args:
            X_train (pd.DataFrame): Training features
            y_train (pd.Series): Training target
            
        Returns:
            Tuple of (X_train_balanced, y_train_balanced)
        """
        undersampler = RandomUnderSampler(random_state=self.random_state)
        X_train_balanced, y_train_balanced = undersampler.fit_resample(X_train, y_train)
        
        X_train_balanced = pd.DataFrame(X_train_balanced, columns=X_train.columns)
        y_train_balanced = pd.Series(y_train_balanced)
        
        print(f"✓ Random Undersampling Applied:")
        print(f"  Original distribution - Normal: {(y_train == 0).sum()}, Fraud: {(y_train == 1).sum()}")
        print(f"  Balanced distribution - Normal: {(y_train_balanced == 0).sum()}, Fraud: {(y_train_balanced == 1).sum()}")
        
        return X_train_balanced, y_train_balanced
    
    def create_preprocessing_pipeline(self) -> Pipeline:
        """
        Create a preprocessing pipeline with scaling.
        
        Returns:
            sklearn Pipeline object
        """
        pipeline = Pipeline([
            ('scaler', StandardScaler())
        ])
        
        return pipeline
    
    def create_imbalance_handling_pipeline(self) -> ImbPipeline:
        """
        Create a pipeline with SMOTE for handling imbalanced data.
        
        Returns:
            imbalanced-learn Pipeline object
        """
        pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=self.random_state)),
        ])
        
        return pipeline


def remove_outliers_iqr(data: pd.DataFrame, column: str, multiplier: float = 1.5) -> pd.DataFrame:
    """
    Remove outliers using Interquartile Range (IQR) method.
    
    Args:
        data (pd.DataFrame): Dataset
        column (str): Column to check for outliers
        multiplier (float): IQR multiplier (default: 1.5)
        
    Returns:
        pd.DataFrame: Dataset without outliers
    """
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    filtered_data = data[(data[column] >= lower_bound) & (data[column] <= upper_bound)]
    removed = len(data) - len(filtered_data)
    
    print(f"✓ Removed {removed} outliers from '{column}'")
    
    return filtered_data


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer new features from existing ones.
    
    Args:
        data (pd.DataFrame): Original dataset
        
    Returns:
        pd.DataFrame: Dataset with engineered features
    """
    data = data.copy()
    
    # Feature engineering example: Amount-based features
    # You can add more features based on domain knowledge
    
    print("✓ Feature engineering completed")
    
    return data
