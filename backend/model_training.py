"""
Model Training and Evaluation Module
Trains multiple ML models and compares their performance
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix, 
                            classification_report)
import config
from data_preprocessing import DataPreprocessor


class ModelTrainer:
    """
    Trains and evaluates multiple machine learning models
    """
    
    def __init__(self):
        self.models = self._initialize_models()
        self.results = {}
        self.trained_models = {}
    
    def _initialize_models(self):
        """Initialize all models with configured parameters"""
        models = {
            'Random Forest': RandomForestClassifier(**config.MODEL_CONFIG['random_forest'], class_weight='balanced'),
            'SVM': SVC(**config.MODEL_CONFIG['svm'], class_weight='balanced'),
            'Logistic Regression': LogisticRegression(**config.MODEL_CONFIG['logistic_regression'], class_weight='balanced'),
            'KNN': KNeighborsClassifier(**config.MODEL_CONFIG['knn']),
            'Decision Tree': DecisionTreeClassifier(**config.MODEL_CONFIG['decision_tree'], class_weight='balanced'),
            'Naive Bayes': GaussianNB(**config.MODEL_CONFIG['naive_bayes'])
        }
        return models
    
    def train_test_split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into training and testing sets"""
        return train_test_split(X, y, test_size=test_size, 
                              random_state=random_state, stratify=y)
    
    def train_models(self, X_train, y_train):
        """Train all models"""
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            self.trained_models[name] = model
        print("Training complete!")
    
    def evaluate_model(self, model, X_test, y_test):
        """Evaluate a single model"""
        y_pred = model.predict(X_test)
        
        # For probability-based metrics
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, y_pred_proba)
        else:
            roc_auc = None
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        return metrics
    
    def evaluate_all_models(self, X_test, y_test):
        """Evaluate all trained models"""
        for name, model in self.trained_models.items():
            print(f"Evaluating {name}...")
            metrics = self.evaluate_model(model, X_test, y_test)
            self.results[name] = metrics
        
        return self.results
    
    def get_results_dataframe(self):
        """Get results as DataFrame for easy comparison"""
        results_df = pd.DataFrame({
            name: {
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1'],
                'ROC-AUC': metrics['roc_auc']
            }
            for name, metrics in self.results.items()
        }).T
        
        return results_df.sort_values('Accuracy', ascending=False)
    
    def get_best_model(self):
        """Get the best performing model"""
        best_name = max(self.results, 
                       key=lambda x: self.results[x]['accuracy'])
        return best_name, self.trained_models[best_name]


def run_full_pipeline(csv_path):
    """
    Run complete ML pipeline
    
    Parameters:
    -----------
    csv_path : str
        Path to CSV dataset
    
    Returns:
    --------
    trainer : ModelTrainer
        Trained model trainer object
    """
    
    # Load and preprocess data
    print("Loading data...")
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data(csv_path)
    
    print("Preprocessing data...")
    # Use 'diabetes' as target column for PIMA dataset
    target_col = 'diabetes' if 'diabetes' in df.columns else 'Outcome'
    X, y, feature_names = preprocessor.preprocess(df, target_column=target_col)
    
    # Split data
    print("Splitting data...")
    X_train, X_test, y_train, y_test = ModelTrainer().train_test_split_data(X, y)
    
    # Train models
    print("\n" + "="*50)
    print("TRAINING MODELS")
    print("="*50 + "\n")
    
    trainer = ModelTrainer()
    trainer.train_models(X_train, y_train)
    
    # Evaluate models
    print("\n" + "="*50)
    print("EVALUATING MODELS")
    print("="*50 + "\n")
    
    trainer.evaluate_all_models(X_test, y_test)
    
    # Display results
    print("\n" + "="*50)
    print("MODEL COMPARISON RESULTS")
    print("="*50 + "\n")
    
    results_df = trainer.get_results_dataframe()
    print(results_df)
    
    best_name, best_model = trainer.get_best_model()
    print(f"\n✅ Best Model: {best_name}")
    print(f"   Accuracy: {trainer.results[best_name]['accuracy']:.4f}")
    print(f"   ROC-AUC: {trainer.results[best_name]['roc_auc']:.4f}")
    
    return trainer


if __name__ == "__main__":
    # Run on PIMA dataset
    trainer = run_full_pipeline(config.DATASET_PATHS['pima'])
