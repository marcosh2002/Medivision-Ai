"""
Prediction Module
Make predictions using trained models
"""

import pickle
import numpy as np
import pandas as pd
from data_preprocessing import DataPreprocessor


class DiabetesPredictorModel:
    """
    Make predictions using trained Random Forest model
    """
    
    def __init__(self, model=None, preprocessor=None):
        self.model = model
        self.preprocessor = preprocessor
    
    def predict(self, input_data):
        """
        Make prediction on new data
        
        Parameters:
        -----------
        input_data : list or ndarray
            Patient health metrics
        
        Returns:
        --------
        prediction : int
            0 = Non-diabetic, 1 = Diabetic
        probability : float
            Confidence score (0-1)
        """
        
        if self.model is None:
            raise ValueError("Model not loaded")
        
        # Ensure input is proper shape
        if isinstance(input_data, list):
            input_data = np.array(input_data).reshape(1, -1)
        
        # Scale input
        input_scaled = self.preprocessor.scaler.transform(input_data)
        
        # Make prediction
        prediction = self.model.predict(input_scaled)[0]
        probability = self.model.predict_proba(input_scaled)[0][prediction]
        
        return {
            'prediction': int(prediction),
            'risk_level': 'High Risk' if prediction == 1 else 'Low Risk',
            'confidence': float(probability)
        }
    
    def predict_batch(self, data_df):
        """
        Make predictions on multiple patients
        
        Parameters:
        -----------
        data_df : DataFrame
            Patient data
        
        Returns:
        --------
        predictions : list
            List of prediction dictionaries
        """
        
        predictions = []
        
        for idx, row in data_df.iterrows():
            pred = self.predict(row.values.reshape(1, -1))
            pred['patient_id'] = idx
            predictions.append(pred)
        
        return predictions
    
    def load_model(self, model_path):
        """Load trained model from file"""
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
    
    def save_model(self, model_path):
        """Save model to file"""
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)


def example_prediction():
    """
    Example: Make prediction on sample patient data
    
    Feature order: Pregnancies, Glucose, BloodPressure, SkinThickness, 
                   Insulin, BMI, DiabetesPedigreeFunction, Age
    """
    
    # Example patient data
    sample_patient = [
        6,      # Pregnancies
        148,    # Glucose
        72,     # BloodPressure
        35,     # SkinThickness
        0,      # Insulin
        33.6,   # BMI
        0.627,  # DiabetesPedigreeFunction
        50      # Age
    ]
    
    print("\n" + "="*60)
    print("EXAMPLE: DIABETES PREDICTION")
    print("="*60)
    
    print("\nSample Patient Data:")
    print(f"  Pregnancies: {sample_patient[0]}")
    print(f"  Glucose: {sample_patient[1]} mg/dL")
    print(f"  Blood Pressure: {sample_patient[2]} mmHg")
    print(f"  BMI: {sample_patient[5]}")
    print(f"  Age: {sample_patient[7]} years")
    
    print("\nNote: To make actual predictions, load a trained model.")
    print("See model_training.py for training instructions.")


if __name__ == "__main__":
    example_prediction()
