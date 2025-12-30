"""
Unit tests for diabetes prediction system
"""

import unittest
import numpy as np
import pandas as pd
from data_preprocessing import DataPreprocessor
from model_training import ModelTrainer
import config


class TestDataPreprocessing(unittest.TestCase):
    """Test data preprocessing module"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.preprocessor = DataPreprocessor()
        
        # Create sample data
        self.sample_df = pd.DataFrame({
            'Pregnancies': [6, 1, 8, 1],
            'Glucose': [148, 85, 183, 89],
            'BloodPressure': [72, 66, 64, 66],
            'SkinThickness': [35, 29, 0, 23],
            'Insulin': [0, 0, 0, 94],
            'BMI': [33.6, 26.6, 23.3, 28.1],
            'DiabetesPedigreeFunction': [0.627, 0.351, 0.672, 0.561],
            'Age': [50, 31, 32, 21],
            'Outcome': [1, 0, 1, 0]
        })
    
    def test_data_loading(self):
        """Test data loading"""
        df = self.sample_df
        self.assertEqual(len(df), 4)
        self.assertEqual(len(df.columns), 9)
    
    def test_missing_value_handling(self):
        """Test missing value handling"""
        df = self.sample_df.copy()
        df.loc[0, 'Glucose'] = np.nan
        
        df_processed = self.preprocessor.handle_missing_values(df)
        self.assertFalse(df_processed['Glucose'].isna().any())
    
    def test_feature_scaling(self):
        """Test feature scaling"""
        X = self.sample_df.drop('Outcome', axis=1).values
        X_scaled = self.preprocessor.scale_features(X, fit=True)
        
        # Check that scaled values are between -3 and 3
        self.assertTrue(np.all(X_scaled >= -3))
        self.assertTrue(np.all(X_scaled <= 3))
    
    def test_preprocessing_pipeline(self):
        """Test complete preprocessing pipeline"""
        X, y, features = self.preprocessor.preprocess(self.sample_df, fit=True)
        
        self.assertEqual(X.shape[0], len(self.sample_df))
        self.assertEqual(X.shape[1], 8)
        self.assertEqual(len(y), len(self.sample_df))
        self.assertEqual(len(features), 8)


class TestModelTraining(unittest.TestCase):
    """Test model training module"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.trainer = ModelTrainer()
        
        # Create sample training data
        np.random.seed(42)
        X_train = np.random.randn(100, 8)
        y_train = np.random.randint(0, 2, 100)
        
        X_test = np.random.randn(30, 8)
        y_test = np.random.randint(0, 2, 30)
        
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
    
    def test_model_initialization(self):
        """Test model initialization"""
        self.assertEqual(len(self.trainer.models), 6)
        self.assertIn('Random Forest', self.trainer.models)
        self.assertIn('SVM', self.trainer.models)
    
    def test_train_test_split(self):
        """Test train-test split"""
        X = np.random.randn(100, 8)
        y = np.random.randint(0, 2, 100)
        
        X_train, X_test, y_train, y_test = self.trainer.train_test_split_data(X, y)
        
        self.assertEqual(len(X_train) + len(X_test), len(X))
        self.assertEqual(len(X_train), 80)
        self.assertEqual(len(X_test), 20)
    
    def test_model_training(self):
        """Test model training"""
        self.trainer.train_models(self.X_train, self.y_train)
        
        self.assertEqual(len(self.trainer.trained_models), 6)
        
        # Check all models are trained
        for name, model in self.trainer.trained_models.items():
            self.assertIsNotNone(model)
    
    def test_model_evaluation(self):
        """Test model evaluation"""
        self.trainer.train_models(self.X_train, self.y_train)
        results = self.trainer.evaluate_all_models(self.X_test, self.y_test)
        
        self.assertEqual(len(results), 6)
        
        # Check all metrics are present
        for name, metrics in results.items():
            self.assertIn('accuracy', metrics)
            self.assertIn('precision', metrics)
            self.assertIn('recall', metrics)
            self.assertIn('f1', metrics)


class TestConfiguration(unittest.TestCase):
    """Test configuration module"""
    
    def test_model_config_exists(self):
        """Test model configuration"""
        self.assertIn('random_forest', config.MODEL_CONFIG)
        self.assertIn('svm', config.MODEL_CONFIG)
    
    def test_dataset_paths_exist(self):
        """Test dataset paths"""
        self.assertIn('pima', config.DATASET_PATHS)
        self.assertIn('brfss', config.DATASET_PATHS)
        self.assertIn('custom', config.DATASET_PATHS)


if __name__ == '__main__':
    unittest.main()
