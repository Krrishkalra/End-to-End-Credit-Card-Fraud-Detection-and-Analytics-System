"""
Main entry point for the Credit Card Fraud Detection System.

This script orchestrates the entire pipeline:
1. Data loading and exploration
2. Data preprocessing
3. Model training with hyperparameter tuning
4. Model evaluation
5. Results comparison
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.utils import (
    create_directories, load_data, save_model, print_dataset_info,
    get_class_distribution, save_metrics_to_file
)
from src.preprocessing import DataPreprocessor, engineer_features
from src.train import ModelTrainer
from src.evaluate import ModelEvaluator


def main():
    """
    Main execution function.
    """
    print("\n" + "="*80)
    print("CREDIT CARD FRAUD DETECTION SYSTEM - TRAINING PIPELINE")
    print("="*80)
    
    # Step 1: Create directories
    print("\n[STEP 1] Creating directories...")
    create_directories()
    
    # Step 2: Load data
    print("\n[STEP 2] Loading data...")
    try:
        data = load_data('dataset/creditcard.csv')
        data = data.sample(n=50000, random_state=42)
        print(f"Dataset shape: {data.shape}")
    except FileNotFoundError:
        print("\n❌ ERROR: Data file not found at 'data/creditcard.csv'")
        print("Please download the dataset from:")
        print("https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        print("\nPlace the creditcard.csv file in the 'data/' directory")
        sys.exit(1)
    
    # Step 3: Exploratory Data Analysis
    print("\n[STEP 3] Exploratory Data Analysis...")
    print_dataset_info(data, target_column='Class')
    
    # Check for missing values
    if data.isnull().sum().sum() > 0:
        print("⚠️  Missing values detected!")
        print(data.isnull().sum())
        data = data.dropna()
        print("✓ Missing values removed")
    
    # Step 4: Data Preprocessing
    print("\n[STEP 4] Data Preprocessing...")
    
    # Separate features and target
    X = data.drop('Class', axis=1)
    y = data['Class']
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(test_size=0.2, random_state=42)
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    
    # Scale features
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
    
    # Step 5: Handle imbalanced data
    print("\n[STEP 5] Handling Imbalanced Data...")
    
    print("\n--- Original Data Distribution ---")
    dist_original = get_class_distribution(pd.concat([y_train, y_test]))
    print(f"Normal: {dist_original['Normal']} ({dist_original['Normal_Percentage']}%)")
    print(f"Fraud: {dist_original['Fraud']} ({dist_original['Fraud_Percentage']}%)")
    print(f"Imbalance Ratio: 1:{dist_original['Imbalance_Ratio']}")
    
    # Apply SMOTE to training data
    X_train_balanced, y_train_balanced = preprocessor.balance_data_smote(
        X_train_scaled, y_train
    )
    
    # Step 6: Train Models
    print("\n[STEP 6] Training Models...")
    
    trainer = ModelTrainer(random_state=42)
    trained_models = trainer.train_all_models(
        X_train_balanced, y_train_balanced,
        tune_hyperparameters=True
    )
    
    # Save models
    print("\n[STEP 7] Saving Trained Models...")
    for model_name, model in trained_models.items():
        model_filename = model_name.lower().replace(' ', '_')
        save_model(model, model_filename)
    
    # Step 8: Evaluate Models
    print("\n[STEP 8] Evaluating Models...")
    
    evaluator = ModelEvaluator(output_dir="outputs/plots")
    models_metrics = {}
    
    for model_name, model in trained_models.items():
        print(f"\nEvaluating {model_name}...")
        
        # Make predictions on test set
        y_pred = model.predict(X_test_scaled)
        
        # Get probabilities if available
        try:
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        except:
            y_pred_proba = model.decision_function(X_test_scaled)
        
        # Calculate metrics
        metrics = evaluator.calculate_metrics(y_test.values, y_pred, y_pred_proba)
        models_metrics[model_name] = metrics
        
        # Print metrics
        evaluator.print_metrics(metrics, model_name)
        
        # Create visualizations
        evaluator.plot_confusion_matrix(y_test.values, y_pred, 
                                       model_name.replace(' ', '_'))
        evaluator.plot_roc_curve(y_test.values, y_pred_proba,
                               model_name.replace(' ', '_'))
        evaluator.plot_precision_recall_curve(y_test.values, y_pred_proba,
                                            model_name.replace(' ', '_'))
        
        # Save metrics
        metrics_to_save = {k: v for k, v in metrics.items() 
                          if k != 'Confusion_Matrix'}
        save_metrics_to_file(metrics_to_save, model_name.replace(' ', '_'))
    
    # Step 9: Model Comparison
    print("\n[STEP 9] Model Comparison...")
    
    comparison_df = evaluator.compare_models(models_metrics)
    evaluator.print_comparison_table(comparison_df)
    evaluator.plot_model_comparison(comparison_df)
    
    # Save comparison
    comparison_df.to_csv('outputs/metrics/model_comparison.csv', index=False)
    print("✓ Comparison saved: outputs/metrics/model_comparison.csv")
    
    # Step 10: Summary
    print("\n" + "="*80)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("="*80)
    
    print("\n📊 Summary:")
    print(f"  ✓ Data loaded: {len(data)} transactions")
    print(f"  ✓ Train set: {len(X_train_balanced)} samples (balanced)")
    print(f"  ✓ Test set: {len(X_test_scaled)} samples")
    print(f"  ✓ Models trained: {len(trained_models)}")
    print(f"  ✓ Models saved: models/")
    print(f"  ✓ Metrics saved: outputs/metrics/")
    print(f"  ✓ Plots saved: outputs/plots/")
    
    print("\n📁 Next Steps:")
    print("  1. Review performance metrics in 'outputs/metrics/'")
    print("  2. Check visualizations in 'outputs/plots/'")
    print("  3. Run the Streamlit app: streamlit run app/app.py")
    print("  4. Deploy the best model to production")
    
    print("\n🎯 Best Model (by ROC-AUC):")
    best_model = comparison_df.loc[comparison_df['ROC-AUC'].idxmax()]
    print(f"  {best_model['Model']}: ROC-AUC = {best_model['ROC-AUC']:.4f}")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
