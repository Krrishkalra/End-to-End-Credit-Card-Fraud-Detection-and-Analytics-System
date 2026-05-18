"""
Configuration settings for Credit Card Fraud Detection System.

This file contains all configurable parameters for the entire project.
Modify these settings to customize the system behavior.
"""

# ============================================================================
# DATA PATHS
# ============================================================================
DATA_PATH = 'data/creditcard.csv'
MODELS_DIR = 'models'
OUTPUTS_DIR = 'outputs'
PLOTS_DIR = 'outputs/plots'
METRICS_DIR = 'outputs/metrics'

# ============================================================================
# DATA PREPROCESSING
# ============================================================================
TEST_SIZE = 0.2  # Proportion of test set
RANDOM_STATE = 42  # Random seed for reproducibility
RANDOM_SEED = 42

# ============================================================================
# IMBALANCE HANDLING
# ============================================================================
USE_SMOTE = True  # Use SMOTE for balancing
USE_CLASS_WEIGHTS = True  # Use class weights in models
UNDERSAMPLING_RATIO = 0.5  # Ratio for undersampling

# ============================================================================
# MODEL TRAINING
# ============================================================================
MODELS_TO_TRAIN = [
    'logistic_regression',
    'svm',
    'random_forest',
    'xgboost'
]

TUNE_HYPERPARAMETERS = True  # Enable hyperparameter tuning
CV_FOLDS = 5  # Cross-validation folds
SCORING_METRIC = 'roc_auc'  # Primary metric for optimization

# ============================================================================
# LOGISTIC REGRESSION HYPERPARAMETERS
# ============================================================================
LR_PARAM_GRID = {
    'C': [0.001, 0.01, 0.1, 1, 10, 100],
    'penalty': ['l2'],
    'solver': ['lbfgs']
}

LR_DEFAULT_PARAMS = {
    'random_state': RANDOM_STATE,
    'max_iter': 1000,
    'class_weight': 'balanced'
}

# ============================================================================
# SVM HYPERPARAMETERS
# ============================================================================
SVM_PARAM_GRID = {
    'C': [0.1, 1, 10, 100],
    'kernel': ['rbf', 'linear'],
    'gamma': ['scale', 'auto']
}

SVM_DEFAULT_PARAMS = {
    'random_state': RANDOM_STATE,
    'class_weight': 'balanced',
    'probability': True
}

# ============================================================================
# RANDOM FOREST HYPERPARAMETERS
# ============================================================================
RF_PARAM_GRID = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

RF_DEFAULT_PARAMS = {
    'random_state': RANDOM_STATE,
    'class_weight': 'balanced',
    'n_jobs': -1
}

# ============================================================================
# XGBOOST HYPERPARAMETERS
# ============================================================================
XGB_PARAM_GRID = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7, 9],
    'learning_rate': [0.01, 0.1, 0.3],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0]
}

XGB_DEFAULT_PARAMS = {
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'eval_metric': 'logloss'
}

# ============================================================================
# EVALUATION METRICS
# ============================================================================
METRICS_TO_CALCULATE = [
    'accuracy',
    'precision',
    'recall',
    'f1',
    'roc_auc'
]

# Threshold for fraud probability
FRAUD_PROBABILITY_THRESHOLD = 0.5

# ============================================================================
# VISUALIZATION
# ============================================================================
PLOT_DPI = 300  # Resolution for saved plots
PLOT_FORMAT = 'png'  # Image format
FIGURE_SIZE_SMALL = (8, 6)
FIGURE_SIZE_MEDIUM = (12, 8)
FIGURE_SIZE_LARGE = (15, 10)

# Color scheme
COLOR_NORMAL = 'green'
COLOR_FRAUD = 'red'
COLOR_PRIMARY = 'steelblue'
COLOR_SECONDARY = 'darkorange'

# ============================================================================
# STREAMLIT APP CONFIGURATION
# ============================================================================
STREAMLIT_THEME = 'light'  # 'light' or 'dark'
MAX_UPLOAD_SIZE_MB = 100  # Maximum file upload size
MODELS_FOR_DROPDOWN = ['Logistic Regression', 'SVM', 'Random Forest', 'XGBoost']

# ============================================================================
# LOGGING
# ============================================================================
LOG_LEVEL = 'INFO'  # 'DEBUG', 'INFO', 'WARNING', 'ERROR'
LOG_FILE = 'fraud_detection.log'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# ============================================================================
# FEATURE NAMES
# ============================================================================
FEATURE_COLUMNS = [
    'Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
    'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
    'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'Amount'
]

TARGET_COLUMN = 'Class'

# PCA Features (V1-V28 are PCA-transformed)
PCA_FEATURES = [f'V{i}' for i in range(1, 29)]

# Original features
ORIGINAL_FEATURES = ['Time', 'Amount']

# ============================================================================
# OUTLIER DETECTION
# ============================================================================
OUTLIER_IQR_MULTIPLIER = 1.5  # IQR multiplier for outlier detection
REMOVE_OUTLIERS = False  # Whether to remove outliers

# ============================================================================
# PERFORMANCE TARGETS (FOR MONITORING)
# ============================================================================
TARGET_ACCURACY = 0.99
TARGET_RECALL = 0.90
TARGET_ROC_AUC = 0.95
TARGET_PRECISION = 0.85

# ============================================================================
# DEPLOYMENT
# ============================================================================
DEPLOYMENT_MODE = False  # Set to True for production
SAVE_PREDICTIONS = True  # Save predictions to file
ENABLE_LOGGING = True  # Enable detailed logging
DEBUG_MODE = False  # Enable debug output

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================
ENGINEER_FEATURES = False  # Enable feature engineering
DROP_FEATURES = []  # Features to drop
FEATURE_SCALING = 'standard'  # 'standard', 'minmax', 'robust'

# ============================================================================
# DATABASE (FOR FUTURE USE)
# ============================================================================
DATABASE_URL = 'sqlite:///fraud_detection.db'
SAVE_TO_DATABASE = False

# ============================================================================
# API CONFIGURATION (FOR FUTURE USE)
# ============================================================================
API_HOST = '0.0.0.0'
API_PORT = 8000
API_DEBUG = False

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_model_params(model_name: str) -> dict:
    """
    Get hyperparameters for a specific model.
    
    Args:
        model_name: Name of the model
        
    Returns:
        Dictionary of parameters
    """
    params = {
        'logistic_regression': LR_DEFAULT_PARAMS,
        'svm': SVM_DEFAULT_PARAMS,
        'random_forest': RF_DEFAULT_PARAMS,
        'xgboost': XGB_DEFAULT_PARAMS
    }
    return params.get(model_name, {})


def get_model_grid(model_name: str) -> dict:
    """
    Get hyperparameter grid for a specific model.
    
    Args:
        model_name: Name of the model
        
    Returns:
        Dictionary of parameter grid
    """
    grids = {
        'logistic_regression': LR_PARAM_GRID,
        'svm': SVM_PARAM_GRID,
        'random_forest': RF_PARAM_GRID,
        'xgboost': XGB_PARAM_GRID
    }
    return grids.get(model_name, {})


if __name__ == "__main__":
    print("Configuration Settings for Fraud Detection System")
    print("=" * 60)
    print(f"Data Path: {DATA_PATH}")
    print(f"Models Directory: {MODELS_DIR}")
    print(f"Outputs Directory: {OUTPUTS_DIR}")
    print(f"\nTest Size: {TEST_SIZE}")
    print(f"Random State: {RANDOM_STATE}")
    print(f"Use SMOTE: {USE_SMOTE}")
    print(f"Tune Hyperparameters: {TUNE_HYPERPARAMETERS}")
    print(f"CV Folds: {CV_FOLDS}")
    print(f"Scoring Metric: {SCORING_METRIC}")
    print(f"\nModels to Train: {', '.join(MODELS_TO_TRAIN)}")
    print(f"Feature Columns: {len(FEATURE_COLUMNS)} features")
    print("=" * 60)
