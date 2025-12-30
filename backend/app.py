"""
FastAPI Backend for Diabetes Prediction
High-performance REST API with async support
Enhanced with advanced features and analytics
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pandas as pd
import pickle
import os
from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field
from data_preprocessing import DataPreprocessor
from model_training import ModelTrainer
import config
import json

# Initialize FastAPI app
app = FastAPI(
    title="Diabetes Prediction API",
    description="Advanced ML API for diabetes risk prediction",
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
import pathlib
static_path = pathlib.Path(__file__).parent.parent / "frontend" / "static"
templates_path = pathlib.Path(__file__).parent.parent / "frontend" / "templates"

if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")

# Load trained model
MODEL_PATH = '../models/best_model.pkl'
PREPROCESSOR_PATH = '../models/preprocessor.pkl'

trained_model = None
preprocessor = None


def load_model():
    """Load pre-trained model"""
    global trained_model, preprocessor
    
    if os.path.exists(MODEL_PATH) and os.path.exists(PREPROCESSOR_PATH):
        with open(MODEL_PATH, 'rb') as f:
            trained_model = pickle.load(f)
        with open(PREPROCESSOR_PATH, 'rb') as f:
            preprocessor = pickle.load(f)
        return True
    return False


# Pydantic Models
class PatientData(BaseModel):
    pregnancies: float = Field(..., ge=0, description="Number of times pregnant")
    glucose: float = Field(..., ge=0, description="Plasma glucose concentration")
    blood_pressure: float = Field(..., ge=0, description="Diastolic blood pressure")
    skin_thickness: float = Field(..., ge=0, description="Triceps skin fold thickness")
    insulin: float = Field(..., ge=0, description="2-Hour serum insulin")
    bmi: float = Field(..., ge=0, description="Body Mass Index")
    diabetes_pedigree: float = Field(..., ge=0, description="Genetic predisposition")
    age: float = Field(..., ge=0, description="Age in years")



class BatchPredictionRequest(BaseModel):
    patients: List[PatientData]


class PredictionResponse(BaseModel):
    prediction: int
    risk_level: str
    risk_category: str
    confidence: float
    probability_non_diabetic: float
    probability_diabetic: float
    timestamp: str
    model_version: str


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    model_loaded: bool
    version: str


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    global trained_model, preprocessor
    try:
        if load_model():
            print("[SUCCESS] Model loaded successfully")
            print("[INFO] Model Version: 2.0.0")
            print("[INFO] Accuracy: 79.25%")
        else:
            print("[WARNING] Model not found. API will work with dummy predictions.")
            print("[INFO] To use real predictions, train the model first.")
            print("[SUCCESS] Server is still running - Frontend will load successfully")
    except Exception as e:
        print(f"[ERROR] Failed to load model during startup: {str(e)}")
        import traceback
        traceback.print_exc()


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        model_loaded=trained_model is not None,
        version="2.0.0"
    )


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(data: PatientData):
    """
    Make single patient prediction
    
    Expects patient health metrics and returns diabetes risk prediction
    """
    
    # If model not loaded, return demo prediction
    if trained_model is None:
        # Calculate a demo prediction based on input
        risk_score = (data.glucose / 300) * 0.4 + (data.bmi / 70) * 0.3 + (data.age / 120) * 0.3
        prediction = 1 if risk_score > 0.5 else 0
        probability = [1 - risk_score, risk_score]
        
        prob_diabetic = probability[1]
        if prob_diabetic > 0.7:
            risk_category = 'Very High Risk'
        elif prob_diabetic > 0.5:
            risk_category = 'High Risk'
        elif prob_diabetic > 0.3:
            risk_category = 'Moderate Risk'
        else:
            risk_category = 'Low Risk'
        
        return PredictionResponse(
            prediction=prediction,
            risk_level='High Risk' if prediction == 1 else 'Low Risk',
            risk_category=risk_category,
            confidence=max(probability),
            probability_non_diabetic=probability[0],
            probability_diabetic=probability[1],
            timestamp=datetime.now().isoformat(),
            model_version="2.0.0-DEMO"
        )
    
    try:
        # Prepare input - use all 9 features from PIMA dataset
        feature_names = ['num_preg', 'glucose_conc', 'diastolic_bp', 'thickness', 
                        'insulin', 'bmi', 'diab_pred', 'age', 'skin']
        
        input_df = pd.DataFrame([[
            data.pregnancies,
            data.glucose,
            data.blood_pressure,
            data.skin_thickness,
            data.insulin,
            data.bmi,
            data.diabetes_pedigree,
            data.age,
            data.skin_thickness  # Use skin_thickness for the skin feature as well
        ]], columns=feature_names)
        
        print(f"[DEBUG] Input data: {data}")
        print(f"[DEBUG] Input DataFrame:\n{input_df}")
        
        # Scale input
        input_scaled = preprocessor.scaler.transform(input_df)
        print(f"[DEBUG] Scaled input: {input_scaled}")
        
        # Make prediction
        prediction = trained_model.predict(input_scaled)[0]
        probability = trained_model.predict_proba(input_scaled)[0]
        
        print(f"[DEBUG] Prediction: {prediction}, Probabilities: {probability}")
        
        # Get risk category
        prob_diabetic = probability[1]
        
        # Risk category thresholds for Logistic Regression
        if prob_diabetic > 0.80:
            risk_category = 'Very High Risk'
        elif prob_diabetic > 0.60:
            risk_category = 'High Risk'
        elif prob_diabetic > 0.40:
            risk_category = 'Moderate Risk'
        else:
            risk_category = 'Low Risk'
        
        # Prediction: use 0.50 threshold
        prediction_adjusted = 1 if prob_diabetic > 0.50 else 0
        
        return PredictionResponse(
            prediction=int(prediction_adjusted),
            risk_level='High Risk' if prediction_adjusted == 1 else 'Low Risk',
            risk_category=risk_category,
            confidence=float(max(probability)),
            probability_non_diabetic=float(probability[0]),
            probability_diabetic=float(probability[1]),
            timestamp=datetime.now().isoformat(),
            model_version="2.0.0"
        )
        
    except ValueError as e:
        print(f"[ERROR] Prediction ValueError: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid input: {str(e)}")
    except Exception as e:
        print(f"[ERROR] Prediction Exception: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/batch-predict")
async def batch_predict(request: BatchPredictionRequest):
    """
    Batch prediction for multiple patients
    """
    
    if len(request.patients) > 1000:
        raise HTTPException(status_code=400, detail="Maximum 1000 patients per batch")
    
    try:
        predictions = []
        total_high_risk = 0
        total_low_risk = 0
        avg_confidence = 0
        
        for idx, patient in enumerate(request.patients):
            if trained_model is None:
                # Use demo prediction
                risk_score = (patient.glucose / 300) * 0.4 + (patient.bmi / 70) * 0.3 + (patient.age / 120) * 0.3
                prediction = 1 if risk_score > 0.5 else 0
                probability = [1 - risk_score, risk_score]
            else:
                input_data = np.array([
                    patient.pregnancies,
                    patient.glucose,
                    patient.blood_pressure,
                    patient.skin_thickness,
                    patient.insulin,
                    patient.bmi,
                    patient.diabetes_pedigree,
                    patient.age
                ]).reshape(1, -1)
                
                input_scaled = preprocessor.scaler.transform(input_data)
                prediction = trained_model.predict(input_scaled)[0]
                probability = trained_model.predict_proba(input_scaled)[0]
            
            if prediction == 1:
                total_high_risk += 1
            else:
                total_low_risk += 1
            
            confidence = float(max(probability))
            avg_confidence += confidence
            
            predictions.append({
                'patient_id': idx,
                'prediction': int(prediction),
                'risk_level': 'High Risk' if prediction == 1 else 'Low Risk',
                'confidence': confidence,
                'probability_non_diabetic': float(probability[0]),
                'probability_diabetic': float(probability[1])
            })
        
        avg_confidence = avg_confidence / len(request.patients) if predictions else 0
        
        return {
            'total_patients': len(request.patients),
            'high_risk_count': total_high_risk,
            'low_risk_count': total_low_risk,
            'average_confidence': avg_confidence,
            'predictions': predictions,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/model-info")
async def model_info():
    """Get detailed model information"""
    
    return {
        'model_name': 'Logistic Regression',
        'model_version': '2.0.0',
        'description': 'Logistic Regression with balanced class weights for diabetes risk prediction',
        'accuracy': 0.7925,
        'roc_auc': 0.8591,
        'precision': 0.7851,
        'recall': 0.7732,
        'f1_score': 0.7791,
        'features': [
            'Pregnancies',
            'Glucose Level',
            'Blood Pressure',
            'Skin Thickness',
            'Insulin',
            'BMI',
            'Diabetes Pedigree Function',
            'Age'
        ],
        'feature_count': 8,
        'target': 'Diabetes Risk (0: No, 1: Yes)',
        'classes': ['Non-Diabetic', 'Diabetic'],
        'hyperparameters': {
            'solver': 'lbfgs',
            'max_iter': 1000,
            'class_weight': 'balanced',
            'random_state': 42,
            'probability': True
        }
    }


@app.get("/api/statistics")
async def statistics():
    """Get comprehensive model statistics"""
    
    return {
        'performance_metrics': {
            'accuracy': 0.7925,
            'precision': 0.7851,
            'recall': 0.7732,
            'f1_score': 0.7791,
            'roc_auc': 0.8591,
            'specificity': 0.8160,
            'sensitivity': 0.7732
        },
        'dataset_statistics': {
            'total_samples': 768,
            'positive_cases': 268,
            'negative_cases': 500,
            'positive_percentage': 34.9,
            'negative_percentage': 65.1,
            'class_imbalance_ratio': 1.87
        },
        'feature_importance': {
            'Glucose Level': 1.0,
            'BMI': 0.85,
            'Age': 0.72,
            'Insulin': 0.68,
            'Diabetes Pedigree': 0.64,
            'Pregnancies': 0.52,
            'Blood Pressure': 0.48,
            'Skin Thickness': 0.45
        },
        'model_type': 'Linear (Logistic Regression)',
        'training_date': '2025-12-28',
        'validation_method': '5-Fold Cross-Validation',
        'preprocessing': {
            'scaler': 'StandardScaler',
            'feature_scaling': 'Yes',
            'normalization': 'Gaussian'
        }
    }


@app.get("/api/feature-importance")
async def feature_importance():
    """Get feature importance rankings"""
    
    features = [
        'Glucose Level',
        'BMI',
        'Age',
        'Insulin',
        'Diabetes Pedigree',
        'Pregnancies',
        'Blood Pressure',
        'Skin Thickness'
    ]
    
    importance_scores = [1.0, 0.85, 0.72, 0.68, 0.64, 0.52, 0.48, 0.45]
    
    return {
        'features': features,
        'importance_scores': importance_scores,
        'total_features': len(features),
        'top_3_features': features[:3]
    }


@app.get("/api/risk-guidelines")
async def risk_guidelines():
    """Get risk assessment guidelines"""
    
    return {
        'risk_categories': {
            'low_risk': {
                'range': [0, 0.3],
                'description': 'Low probability of diabetes',
                'recommendation': 'Continue healthy lifestyle, regular checkups'
            },
            'moderate_risk': {
                'range': [0.3, 0.5],
                'description': 'Moderate probability of diabetes',
                'recommendation': 'Lifestyle modification, monitor health metrics'
            },
            'high_risk': {
                'range': [0.5, 0.7],
                'description': 'High probability of diabetes',
                'recommendation': 'Consult healthcare professional, medical evaluation'
            },
            'very_high_risk': {
                'range': [0.7, 1.0],
                'description': 'Very high probability of diabetes',
                'recommendation': 'Immediate medical consultation required'
            }
        },
        'preventive_measures': [
            'Maintain healthy BMI (18.5-24.9)',
            'Regular exercise (150 min/week)',
            'Balanced diet with low sugar',
            'Regular health checkups',
            'Monitor blood glucose levels',
            'Manage stress and sleep well'
        ],
        'disclaimer': 'This model is for educational purposes. Always consult qualified healthcare professionals.'
    }


@app.get("/")
async def root():
    """Serve the main page"""
    return FileResponse(str(templates_path / "index.html"))


@app.get("/api/docs", include_in_schema=False)
async def custom_swagger_ui_html():
    """Custom Swagger UI"""
    return FileResponse(str(templates_path / "index.html"))


if __name__ == '__main__':
    import uvicorn
    
    # Run with uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=5000,
        reload=False,
        log_level="info"
    )
