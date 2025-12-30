# Model Configuration
MODEL_CONFIG = {
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 15,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'random_state': 42,
        'n_jobs': -1
    },
    'svm': {
        'kernel': 'rbf',
        'C': 1.0,
        'probability': True,
        'random_state': 42
    },
    'logistic_regression': {
        'max_iter': 1000,
        'random_state': 42,
        'solver': 'lbfgs'
    },
    'knn': {
        'n_neighbors': 5,
        'weights': 'uniform',
        'algorithm': 'auto'
    },
    'decision_tree': {
        'max_depth': 10,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'random_state': 42
    },
    'naive_bayes': {}
}

# Data Configuration
DATA_CONFIG = {
    'train_test_split': 0.2,
    'random_state': 42,
    'scaling_method': 'standard'  # StandardScaler
}

# Model Evaluation Metrics
EVALUATION_METRICS = [
    'accuracy',
    'precision',
    'recall',
    'f1',
    'roc_auc',
    'confusion_matrix'
]

# Dataset Paths
DATASET_PATHS = {
    'pima': '../data/pima-data.csv',
    'brfss': '../data/diabetes_012_health_indicators_BRFSS2015.csv',
    'custom': '../data/diabetes_prediction_dataset.csv'
}

# Model Parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
