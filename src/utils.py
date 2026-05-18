"""
Utility functions for the Credit Card Fraud Detection System.

This module contains reusable functions for loading data, saving/loading models,
and creating directories.
"""

import os
import joblib
import pandas as pd
import numpy as np
from typing import Tuple, Any
from pathlib import Path


def create_directories() -> None:
    """
    Create necessary directory structure for the project.
    
    Creates:
    - models/
    - outputs/plots/
    - outputs/metrics/
    """
    directories = [
        'models',
        'outputs',
        'outputs/plots',
        'outputs/metrics'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"✓ Directory '{directory}' created/verified")


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load CSV data from file.
    
    Args:
        filepath (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Loaded dataset
        
    Raises:
        FileNotFoundError: If file doesn't exist
        pd.errors.EmptyDataError: If file is empty
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
    
    try:
        data = pd.read_csv(filepath)
        print(f"✓ Data loaded successfully: {data.shape[0]} rows, {data.shape[1]} columns")
        return data
    except pd.errors.EmptyDataError:
        raise pd.errors.EmptyDataError(f"Data file is empty: {filepath}")
    except Exception as e:
        raise Exception(f"Error loading data: {str(e)}")


def save_model(model: Any, model_name: str) -> None:
    """
    Save trained model using joblib.
    
    Args:
        model: Trained model object
        model_name (str): Name of the model (without .pkl extension)
    """
    filepath = f"models/{model_name}.pkl"
    joblib.dump(model, filepath)
    print(f"✓ Model saved: {filepath}")


def load_model(model_name: str) -> Any:
    """
    Load trained model from file.
    
    Args:
        model_name (str): Name of the model (without .pkl extension)
        
    Returns:
        Trained model object
        
    Raises:
        FileNotFoundError: If model file doesn't exist
    """
    filepath = f"models/{model_name}.pkl"
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")
    
    model = joblib.load(filepath)
    print(f"✓ Model loaded: {filepath}")
    return model


def get_class_distribution(data, target_column='Class'):
    """
    Calculate class distribution statistics
    """

    import pandas as pd

    # Handle Series input
    if isinstance(data, pd.Series):
        counts = data.value_counts()

    # Handle DataFrame input
    else:
        counts = data[target_column].value_counts()

    normal = counts.get(0, 0)
    fraud = counts.get(1, 0)

    total = normal + fraud

    normal_percentage = round((normal / total) * 100, 2)
    fraud_percentage = round((fraud / total) * 100, 2)

    imbalance_ratio = round(normal / fraud, 2) if fraud != 0 else 0

    distribution = {
        'Normal': normal,
        'Fraud': fraud,
        'Normal_Percentage': normal_percentage,
        'Fraud_Percentage': fraud_percentage,
        'Imbalance_Ratio': imbalance_ratio
    }

    return distribution

def print_dataset_info(data: pd.DataFrame, target_column: str = 'Class') -> None:
    """
    Print comprehensive dataset information.
    
    Args:
        data (pd.DataFrame): Dataset
        target_column (str): Name of target column
    """
    print("\n" + "="*60)
    print("DATASET INFORMATION")
    print("="*60)
    print(f"Shape: {data.shape[0]} rows × {data.shape[1]} columns")
    print(f"Missing values: {data.isnull().sum().sum()}")
    
    dist = get_class_distribution(data, target_column)
    print(f"\nClass Distribution:")
    print(f"  Normal transactions: {dist['Normal']} ({dist['Normal_Percentage']}%)")
    print(f"  Fraudulent transactions: {dist['Fraud']} ({dist['Fraud_Percentage']}%)")
    print(f"  Imbalance Ratio: 1:{dist['Imbalance_Ratio']}")
    print("="*60 + "\n")


def save_metrics_to_file(metrics: dict, model_name: str) -> None:
    """
    Save evaluation metrics to a text file.
    
    Args:
        metrics (dict): Dictionary of metrics
        model_name (str): Name of the model
    """
    filepath = f"outputs/metrics/{model_name}_metrics.txt"
    
    with open(filepath, 'w') as f:
        f.write(f"Model: {model_name}\n")
        f.write("="*50 + "\n")
        for key, value in metrics.items():
            if isinstance(value, float):
                f.write(f"{key}: {value:.4f}\n")
            else:
                f.write(f"{key}: {value}\n")
    
    print(f"✓ Metrics saved: {filepath}")
