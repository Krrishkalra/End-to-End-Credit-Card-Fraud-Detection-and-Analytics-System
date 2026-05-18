"""
Model evaluation and metrics calculation.

This module handles:
- Calculation of evaluation metrics
- Comparison of multiple models
- Visualization of metrics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve,
    classification_report
)
from typing import Dict, Any, Tuple
import os


class ModelEvaluator:
    """
    Evaluates model performance using multiple metrics.
    
    Calculates:
    - Accuracy, Precision, Recall, F1-score
    - ROC-AUC, Confusion Matrix
    - ROC and Precision-Recall curves
    """
    
    def __init__(self, output_dir: str = "outputs/plots"):
        """
        Initialize evaluator.
        
        Args:
            output_dir (str): Directory to save plots
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                         y_pred_proba: np.ndarray = None) -> Dict[str, Any]:
        """
        Calculate comprehensive evaluation metrics.
        
        Args:
            y_true (np.ndarray): True labels
            y_pred (np.ndarray): Predicted labels
            y_pred_proba (np.ndarray): Prediction probabilities (optional)
            
        Returns:
            Dict: Dictionary containing all metrics
        """
        metrics = {
            'Accuracy': accuracy_score(y_true, y_pred),
            'Precision': precision_score(y_true, y_pred),
            'Recall': recall_score(y_true, y_pred),
            'F1-Score': f1_score(y_true, y_pred),
        }
        
        # Calculate ROC-AUC if probabilities are provided
        if y_pred_proba is not None:
            metrics['ROC-AUC'] = roc_auc_score(y_true, y_pred_proba)
        else:
            metrics['ROC-AUC'] = 'N/A'
        
        # Add confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['Confusion_Matrix'] = cm
        metrics['TN'] = cm[0, 0]
        metrics['FP'] = cm[0, 1]
        metrics['FN'] = cm[1, 0]
        metrics['TP'] = cm[1, 1]
        
        return metrics
    
    def print_metrics(self, metrics: Dict[str, Any], model_name: str) -> None:
        """
        Print metrics in a formatted way.
        
        Args:
            metrics (Dict): Metrics dictionary
            model_name (str): Name of the model
        """
        print("\n" + "="*60)
        print(f"METRICS FOR: {model_name}")
        print("="*60)
        
        print(f"Accuracy:  {metrics['Accuracy']:.4f}")
        print(f"Precision: {metrics['Precision']:.4f}")
        print(f"Recall:    {metrics['Recall']:.4f}")
        print(f"F1-Score:  {metrics['F1-Score']:.4f}")
        
        if metrics['ROC-AUC'] != 'N/A':
            print(f"ROC-AUC:   {metrics['ROC-AUC']:.4f}")
        
        print("\nConfusion Matrix:")
        cm = metrics['Confusion_Matrix']
        print(f"  True Negatives:  {metrics['TN']}")
        print(f"  False Positives: {metrics['FP']}")
        print(f"  False Negatives: {metrics['FN']}")
        print(f"  True Positives:  {metrics['TP']}")
        
        print("="*60 + "\n")
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, 
                            model_name: str) -> None:
        """
        Plot and save confusion matrix.
        
        Args:
            y_true (np.ndarray): True labels
            y_pred (np.ndarray): Predicted labels
            model_name (str): Name of the model
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                   xticklabels=['Normal', 'Fraud'],
                   yticklabels=['Normal', 'Fraud'])
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        filepath = f"{self.output_dir}/confusion_matrix_{model_name}.png"
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Confusion matrix saved: {filepath}")
    
    def plot_roc_curve(self, y_true: np.ndarray, y_pred_proba: np.ndarray, 
                      model_name: str) -> None:
        """
        Plot and save ROC curve.
        
        Args:
            y_true (np.ndarray): True labels
            y_pred_proba (np.ndarray): Prediction probabilities
            model_name (str): Name of the model
        """
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = roc_auc_score(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        filepath = f"{self.output_dir}/roc_curve_{model_name}.png"
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ ROC curve saved: {filepath}")
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_pred_proba: np.ndarray, 
                                   model_name: str) -> None:
        """
        Plot and save Precision-Recall curve.
        
        Args:
            y_true (np.ndarray): True labels
            y_pred_proba (np.ndarray): Prediction probabilities
            model_name (str): Name of the model
        """
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='darkgreen', lw=2, label='Precision-Recall curve')
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(f'Precision-Recall Curve - {model_name}', fontsize=14, fontweight='bold')
        plt.legend(loc="best", fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        filepath = f"{self.output_dir}/precision_recall_curve_{model_name}.png"
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Precision-Recall curve saved: {filepath}")
    
    def compare_models(self, models_metrics: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """
        Compare metrics across multiple models.
        
        Args:
            models_metrics (Dict): Dictionary of model names and their metrics
            
        Returns:
            pd.DataFrame: Comparison dataframe
        """
        comparison_data = []
        
        for model_name, metrics in models_metrics.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': metrics['Accuracy'],
                'Precision': metrics['Precision'],
                'Recall': metrics['Recall'],
                'F1-Score': metrics['F1-Score'],
                'ROC-AUC': metrics['ROC-AUC'] if metrics['ROC-AUC'] != 'N/A' else 0
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        return comparison_df
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame) -> None:
        """
        Plot comparison of models across metrics.
        
        Args:
            comparison_df (pd.DataFrame): Comparison dataframe
        """
        metrics_cols = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for idx, metric in enumerate(metrics_cols):
            ax = axes[idx]
            comparison_df.sort_values(metric, ascending=False).plot(
                x='Model', y=metric, kind='bar', ax=ax, legend=False, color='steelblue'
            )
            ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
            ax.set_ylabel(metric, fontsize=11)
            ax.set_xlabel('Model', fontsize=11)
            ax.set_ylim([0, 1])
            ax.grid(axis='y', alpha=0.3)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        
        # Hide the 6th subplot
        axes[5].axis('off')
        
        plt.tight_layout()
        filepath = f"{self.output_dir}/model_comparison.png"
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Model comparison plot saved: {filepath}")
    
    def print_comparison_table(self, comparison_df: pd.DataFrame) -> None:
        """
        Print model comparison table.
        
        Args:
            comparison_df (pd.DataFrame): Comparison dataframe
        """
        print("\n" + "="*90)
        print("MODEL PERFORMANCE COMPARISON")
        print("="*90)
        print(comparison_df.to_string(index=False))
        print("="*90 + "\n")
        
        # Print best model for each metric
        print("Best Models by Metric:")
        for col in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']:
            best_model = comparison_df.loc[comparison_df[col].idxmax(), 'Model']
            best_score = comparison_df[col].max()
            print(f"  {col}: {best_model} ({best_score:.4f})")
        print()
