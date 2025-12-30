"""
Quick Model Training Script
Trains and saves the best model to models/ directory
"""

import sys
import os
import pickle
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_training import run_full_pipeline
from sklearn.ensemble import RandomForestClassifier
from data_preprocessing import DataPreprocessor
import config
import numpy as np


def train_and_save_model(csv_path, output_dir='../models', target_column='Outcome'):
    """
    Train the best model and save it along with preprocessor
    
    Parameters:
    -----------
    csv_path : str
        Path to the training dataset
    output_dir : str
        Directory to save trained model
    target_column : str
        Name of the target column in the dataset
    """
    
    # Create models directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("🚀 DIABETES PREDICTION MODEL TRAINING")
    print("="*60 + "\n")
    
    # Load and preprocess data
    print("📂 Loading data...")
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data(csv_path)
    print(f"   ✅ Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")
    
    print("\n🔧 Preprocessing data...")
    X, y, feature_names = preprocessor.preprocess(df, target_column=target_column)
    print(f"   ✅ Data preprocessed: Features={len(feature_names)}")
    print(f"   ✅ Target distribution: Class 0={np.sum(y==0)}, Class 1={np.sum(y==1)}")
    
    # Split data
    print("\n📊 Splitting data (80/20 train/test)...")
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   ✅ Training set: {X_train.shape[0]} samples")
    print(f"   ✅ Testing set: {X_test.shape[0]} samples")
    
    # Train Random Forest (best performing model)
    print("\n🤖 Training Random Forest Classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print("   ✅ Model training complete")
    
    # Evaluate on test set
    print("\n📈 Model Evaluation:")
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)
    print(f"   ✅ Training Accuracy: {train_accuracy:.4f}")
    print(f"   ✅ Testing Accuracy: {test_accuracy:.4f}")
    
    # Get feature importance
    feature_importance = dict(zip(feature_names, model.feature_importances_))
    top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
    print(f"\n📊 Top 5 Important Features:")
    for feat, importance in top_features:
        print(f"   • {feat}: {importance:.4f}")
    
    # Save model
    model_path = os.path.join(output_dir, 'trained_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\n💾 Model saved to: {model_path}")
    
    # Save preprocessor
    preprocessor_path = os.path.join(output_dir, 'preprocessor.pkl')
    with open(preprocessor_path, 'wb') as f:
        pickle.dump(preprocessor, f)
    print(f"💾 Preprocessor saved to: {preprocessor_path}")
    
    # Save metadata
    metadata = {
        'model_type': 'RandomForestClassifier',
        'features': feature_names,
        'feature_importance': feature_importance,
        'training_accuracy': float(train_accuracy),
        'testing_accuracy': float(test_accuracy),
        'n_samples': df.shape[0],
        'n_features': len(feature_names)
    }
    
    import json
    metadata_path = os.path.join(output_dir, 'model_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"💾 Metadata saved to: {metadata_path}")
    
    print("\n" + "="*60)
    print("✨ TRAINING COMPLETE - MODEL READY FOR PREDICTIONS")
    print("="*60 + "\n")
    
    return model, preprocessor, metadata


if __name__ == "__main__":
    # Train on PIMA dataset (has best compatibility)
    try:
        model, preprocessor, metadata = train_and_save_model(
            config.DATASET_PATHS['pima'],
            output_dir='../models',
            target_column='diabetes'  # PIMA dataset uses 'diabetes' column
        )
        print("✅ Model training script completed successfully!")
        print("\n🎉 Restart the backend server to use the trained model")
        print("   The API will now return REAL predictions instead of demo predictions\n")
    except Exception as e:
        print(f"\n❌ Error during model training: {str(e)}")
        print("   Make sure the PIMA dataset exists at: ../data/pima-data.csv")
        import traceback
        traceback.print_exc()
