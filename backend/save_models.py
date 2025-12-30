"""
Save trained models and preprocessor for API use
"""

import pickle
import os
import sys
from model_training import ModelTrainer, DataPreprocessor
import config

# Create models directory if it doesn't exist
models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(models_dir, exist_ok=True)

print("Training and saving models...")

# Load and preprocess data
preprocessor = DataPreprocessor()
df = preprocessor.load_data(config.DATASET_PATHS['pima'])

target_col = 'diabetes' if 'diabetes' in df.columns else 'Outcome'
X, y, feature_names = preprocessor.preprocess(df, target_column=target_col)

# Split data
trainer = ModelTrainer()
X_train, X_test, y_train, y_test = trainer.train_test_split_data(X, y)

# Train models
trainer.train_models(X_train, y_train)

# Get best model (Logistic Regression - gives better probability calibration than SVM)
best_name = 'Logistic Regression'
best_model = trainer.trained_models[best_name]

# Save model and preprocessor
model_path = os.path.join(models_dir, 'best_model.pkl')
preprocessor_path = os.path.join(models_dir, 'preprocessor.pkl')

with open(model_path, 'wb') as f:
    pickle.dump(best_model, f)
    print(f"✅ Model saved to: {model_path}")

with open(preprocessor_path, 'wb') as f:
    pickle.dump(preprocessor, f)
    print(f"✅ Preprocessor saved to: {preprocessor_path}")

# Evaluate best model
results = trainer.evaluate_all_models(X_test, y_test)
best_results = results[best_name]

print(f"\n{'='*50}")
print(f"Best Model: {best_name}")
print(f"{'='*50}")
print(f"Accuracy:  {best_results['accuracy']:.4f}")
print(f"Precision: {best_results['precision']:.4f}")
print(f"Recall:    {best_results['recall']:.4f}")
print(f"F1-Score:  {best_results['f1']:.4f}")
print(f"ROC-AUC:   {best_results['roc_auc']:.4f}")
print(f"\n✅ Models ready for API!")
