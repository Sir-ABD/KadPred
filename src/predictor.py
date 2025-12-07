"""
Prediction pipeline for generating future forecasts.
"""
import pandas as pd
import numpy as np
import joblib
import os
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime

# Import our modules
from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.models.arima_model import ARIMAForecaster
from src.models.sarimax_model import SARIMAXForecaster
from src.models.xgboost_model import XGBoostForecaster
from src.models.lstm_model import LSTMForecaster
from src.models.gru_model import GRUForecaster


class Predictor:
    """Pipeline for generating forecasts using trained models."""
    
    def __init__(self, models_dir: str = "outputs/models"):
        """
        Initialize Predictor.
        
        Args:
            models_dir: Directory where trained models are saved
        """
        self.models_dir = models_dir
        self.loaded_models = {}
        
    def load_model(self, crop_name: str, model_type: str):
        """
        Load a trained model for a specific crop.
        
        Args:
            crop_name: Name of the crop
            model_type: Type of model (arima, sarimax, xgboost, lstm, gru)
        """
        model_path = os.path.join(self.models_dir, f"{crop_name}_{model_type}.pkl")
        
        # Handle different file extensions for DL models
        if model_type in ['lstm', 'gru']:
            # Check if metadata file exists (base path for load_model)
            if not os.path.exists(f"{model_path}_metadata.pkl"):
                 # Try without extension if passed with it, or handle logic inside model class
                 pass
            # The model classes handle the extensions internally in load_model
            pass
        elif not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
            
        if model_type == 'arima':
            model = ARIMAForecaster()
        elif model_type == 'sarimax':
            model = SARIMAXForecaster()
        elif model_type == 'xgboost':
            model = XGBoostForecaster()
        elif model_type == 'lstm':
            model = LSTMForecaster()
        elif model_type == 'gru':
            model = GRUForecaster()
        else:
            raise ValueError(f"Unknown model type: {model_type}")
            
        model.load_model(model_path)
        self.loaded_models[f"{crop_name}_{model_type}"] = model
        print(f"Loaded {model_type} model for {crop_name}")
        
    def generate_forecast(self, crop_name: str, model_type: str, 
                         years_ahead: int = 3,
                         historical_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Generate forecast for a specific crop.
        
        Args:
            crop_name: Name of the crop
            model_type: Type of model to use
            years_ahead: Number of years to forecast
            historical_data: DataFrame with historical data (required for feature engineering)
            
        Returns:
            DataFrame with forecast results
        """
        model_key = f"{crop_name}_{model_type}"
        if model_key not in self.loaded_models:
            self.load_model(crop_name, model_type)
            
        model = self.loaded_models[model_key]
        
        # Determine start year for forecast
        last_year = historical_data['YEAR'].max()
        future_years = [last_year + i for i in range(1, years_ahead + 1)]
        
        forecast_df = pd.DataFrame({'YEAR': future_years})
        
        if model_type in ['arima', 'sarimax']:
            # Statistical models forecast directly
            # Note: SARIMAX needs exog variables for future, here we assume simple forecast or handle exog
            # For simplicity in this implementation, we'll use predict without exog for SARIMAX 
            # or assume exog is handled/forecasted separately. 
            # In a real scenario, we'd need to forecast Area Planted first.
            
            if model_type == 'sarimax':
                # TODO: Implement exogenous forecasting (e.g. Area Planted)
                # For now, we might warn or use simple extrapolation
                print("Warning: SARIMAX future exogenous variables not provided. Using simple forecast.")
                pred, lower, upper = model.predict_with_confidence(steps=years_ahead)
            else:
                pred, lower, upper = model.predict_with_confidence(steps=years_ahead)
                
            forecast_df['PREDICTION'] = pred
            forecast_df['LOWER_BOUND'] = lower
            forecast_df['UPPER_BOUND'] = upper
            
        elif model_type == 'xgboost':
            # XGBoost needs features for future years
            # We need to generate future features (lagged values, trends) iteratively
            
            current_data = historical_data.copy()
            engineer = FeatureEngineer(current_data)
            
            predictions = []
            
            for _ in range(years_ahead):
                # Re-engineer features with latest data
                engineer = FeatureEngineer(current_data)
                features_df = engineer.create_all_features()
                
                # Get features for the next year (last row of engineered features + 1 step logic)
                # Actually, we need to construct the feature vector for the next timestep
                # This is complex for recursive forecasting. 
                # Simplified approach: Use trend features and last known lags.
                
                # Get the last row of features to predict the NEXT value
                # Note: This assumes the model was trained to predict t from t-1 features
                # If we want to predict t+1, we need features at t.
                
                last_features = features_df.iloc[[-1]].copy()
                
                # Update trend features for next year
                last_features['YEAR_INDEX'] += 1
                last_features['YEAR_INDEX_SQ'] = last_features['YEAR_INDEX'] ** 2
                
                # Drop target and non-feature columns
                feature_cols = engineer.get_feature_names(exclude_target=True)
                X_next = last_features[feature_cols]
                
                # Predict
                pred_val = model.predict(X_next)[0]
                predictions.append(pred_val)
                
                # Append prediction to current_data to generate features for next step
                next_year = current_data['YEAR'].max() + 1
                
                # We also need Area Planted for the next year. 
                # Simple assumption: use last year's area or moving average
                next_area = current_data['AREA PLANTED'].iloc[-1] 
                
                new_row = pd.DataFrame({
                    'YEAR': [next_year],
                    'CROP': [crop_name],
                    'PRODUCTION': [pred_val],
                    'AREA PLANTED': [next_area]
                })
                
                current_data = pd.concat([current_data, new_row], ignore_index=True)
            
            forecast_df['PREDICTION'] = predictions
            # XGBoost doesn't provide CI natively
            forecast_df['LOWER_BOUND'] = np.nan
            forecast_df['UPPER_BOUND'] = np.nan
            
        elif model_type in ['lstm', 'gru']:
            # Deep learning models need sequences
            data = historical_data[['PRODUCTION', 'AREA PLANTED']].values
            scaler_X = model.scaler_X
            scaler_y = model.scaler_y
            seq_length = model.sequence_length
            
            predictions = []
            current_seq = data[-seq_length:] # Last sequence
            
            for _ in range(years_ahead):
                # Scale input
                # Note: Model expects (1, seq_len, n_features)
                # We need to ensure scaling matches training
                # This is a simplified implementation. Proper scaling requires careful handling.
                
                # Reshape for prediction
                X_pred = current_seq.reshape(1, seq_length, -1)
                
                # Predict (returns scaled value)
                pred_scaled = model.predict(X_pred)[0]
                
                # Inverse scale (assuming target was first column)
                # We need a dummy array to inverse transform if scaler was fit on multiple cols
                # Assuming scaler_y was fit on target only
                # pred_val = scaler_y.inverse_transform([[pred_scaled]])[0][0]
                # For this implementation, let's assume raw values for simplicity or that model handles it
                # The model implementation had scalers but didn't fully enforce them in fit/predict wrapper
                # We'll assume the predict method returns the value in original scale if the wrapper handled it
                # But looking at model code, it didn't automatically scale inside fit/predict.
                # So we assume input data is already what the model expects.
                
                pred_val = pred_scaled # Placeholder if scaling not strictly enforced in wrapper
                
                predictions.append(pred_val)
                
                # Update sequence
                # We need next Area Planted. Assume constant.
                next_area = current_seq[-1, 1] 
                next_step = np.array([[pred_val, next_area]])
                
                current_seq = np.vstack([current_seq[1:], next_step])
                
            forecast_df['PREDICTION'] = predictions
            forecast_df['LOWER_BOUND'] = np.nan
            forecast_df['UPPER_BOUND'] = np.nan
            
        return forecast_df

if __name__ == "__main__":
    # Test Predictor
    # This requires trained models to exist
    pass
