"""
Data Preprocessing Module
Handles data cleaning, feature scaling, and preparation for model training
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


class DataPreprocessor:
    """
    Preprocesses diabetes dataset for machine learning models
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='mean')
        self.feature_names = None
        self.is_fitted = False
    
    def load_data(self, filepath):
        """Load CSV data"""
        return pd.read_csv(filepath)
    
    def handle_missing_values(self, df):
        """Handle missing values using mean imputation"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = self.imputer.fit_transform(df[numeric_cols])
        return df
    
    def remove_outliers(self, df, columns=None, method='iqr'):
        """Remove outliers using IQR method"""
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns
        
        if method == 'iqr':
            Q1 = df[columns].quantile(0.25)
            Q3 = df[columns].quantile(0.75)
            IQR = Q3 - Q1
            
            mask = ~((df[columns] < (Q1 - 1.5 * IQR)) | (df[columns] > (Q3 + 1.5 * IQR))).any(axis=1)
            df = df[mask]
        
        return df.reset_index(drop=True)
    
    def scale_features(self, X, fit=False):
        """Scale features using StandardScaler"""
        if fit:
            X_scaled = self.scaler.fit_transform(X)
            self.is_fitted = True
        else:
            if not self.is_fitted:
                raise ValueError("Scaler must be fitted before transform")
            X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def preprocess(self, df, target_column='Outcome', fit=True):
        """
        Complete preprocessing pipeline
        
        Parameters:
        -----------
        df : DataFrame
            Input dataset
        target_column : str
            Name of target column
        fit : bool
            Whether to fit scaler on this data
        
        Returns:
        --------
        X : ndarray
            Preprocessed features
        y : ndarray
            Target values
        feature_names : list
            Names of features
        """
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Remove outliers
        df = self.remove_outliers(df)
        
        # Separate features and target
        X = df.drop(target_column, axis=1)
        # Convert boolean to int if needed (for PIMA dataset)
        if df[target_column].dtype == bool:
            y = df[target_column].astype(int)
        else:
            y = df[target_column]
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Scale features
        X_scaled = self.scale_features(X, fit=fit)
        
        return X_scaled, y.values, self.feature_names
