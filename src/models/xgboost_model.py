"""
XGBoost model implementation for crop production forecasting.
"""
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
from typing import Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class XGBoostForecaster:
    """XGBoost Regressor for time-series forecasting."""
    
    def __init__(self, params: Optional[Dict] = None):
        """
        Initialize XGBoost forecaster.
        
        Args:
            params: XGBoost parameters dictionary
        """
        self.params = params or {
            'objective': 'reg:squarederror',
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42
        }
        self.model = None
        self.feature_importance = None
        
    def tune_hyperparameters(self, X_train: pd.DataFrame, y_train: pd.Series,
                            method: str = 'grid', cv_splits: int = 5) -> Dict:
        """
        Tune hyperparameters using cross-validation.
        
        Args:
            X_train: Training features
            y_train: Training target
            method: 'grid' or 'random' search
            cv_splits: Number of CV splits
            
        Returns:
            Best parameters dictionary
        """
        print(f"Tuning hyperparameters using {method} search...")
        
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.3],
            'subsample': [0.7, 0.8, 0.9],
            'colsample_bytree': [0.7, 0.8, 0.9],
            'min_child_weight': [1, 3, 5]
        }
        
        base_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            random_state=42
        )
        
        # Use TimeSeriesSplit for cross-validation
        tscv = TimeSeriesSplit(n_splits=cv_splits)
        
        if method == 'grid':
            search = GridSearchCV(
                base_model,
                param_grid,
                cv=tscv,
                scoring='neg_mean_squared_error',
                n_jobs=-1,
                verbose=1
            )
        else:  # random search
            search = RandomizedSearchCV(
                base_model,
                param_grid,
                n_iter=20,
                cv=tscv,
                scoring='neg_mean_squared_error',
                n_jobs=-1,
                verbose=1,
                random_state=42
            )
        
        search.fit(X_train, y_train)
        
        print(f"Best parameters: {search.best_params_}")
        print(f"Best CV score (RMSE): {np.sqrt(-search.best_score_):.2f}")
        
        self.params.update(search.best_params_)
        
        return search.best_params_
    
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series,
            X_val: Optional[pd.DataFrame] = None,
            y_val: Optional[pd.Series] = None,
            tune: bool = False) -> 'XGBoostForecaster':
        """
        Fit XGBoost model to training data.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (optional)
            y_val: Validation target (optional)
            tune: Whether to tune hyperparameters
            
        Returns:
            Self
        """
        if tune:
            self.tune_hyperparameters(X_train, y_train)
        
        print(f"\nFitting XGBoost model with parameters:")
        print(self.params)
        
        self.model = xgb.XGBRegressor(**self.params)
        
        # Prepare evaluation set if validation data provided
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False
        )
        
        # Store feature importance
        self.feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("Model fitted successfully!")
        print("\nTop 10 Most Important Features:")
        print(self.feature_importance.head(10))
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Features for prediction
            
        Returns:
            Array of predictions
        """
        if self.model is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        predictions = self.model.predict(X)
        
        return predictions
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """
        Evaluate model on test data.
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            Dictionary of evaluation metrics
        """
        predictions = self.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
        
        # R-squared
        from sklearn.metrics import r2_score
        r2 = r2_score(y_test, predictions)
        
        metrics = {
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'R2': r2
        }
        
        print(f"\nModel Evaluation:")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAE: {mae:.2f}")
        print(f"MAPE: {mape:.2f}%")
        print(f"R²: {r2:.4f}")
        
        return metrics
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance DataFrame.
        
        Returns:
            DataFrame with features and their importance scores
        """
        if self.feature_importance is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        return self.feature_importance
    
    def save_model(self, filepath: str):
        """Save fitted model to file."""
        if self.model is None:
            raise ValueError("No fitted model to save.")
        
        joblib.dump({
            'model': self.model,
            'params': self.params,
            'feature_importance': self.feature_importance
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load fitted model from file."""
        data = joblib.load(filepath)
        self.model = data['model']
        self.params = data['params']
        self.feature_importance = data['feature_importance']
        print(f"Model loaded from {filepath}")


if __name__ == "__main__":
    # Test XGBoost model
    import sys
    sys.path.append('..')
    from data_loader import DataLoader
    from feature_engineering import FeatureEngineer
    from data_splitter import TimeSeriesSplitter
    
    loader = DataLoader("../Kaduna_State_Agricultural_Production_Data.csv")
    loader.clean_data()
    
    # Get Maize data
    maize_df = loader.get_crop_data('Maize')
    
    # Engineer features
    engineer = FeatureEngineer(maize_df)
    features_df = engineer.create_all_features()
    features_df = features_df.dropna()
    
    # Split data
    splitter = TimeSeriesSplitter(features_df)
    train_df, val_df, test_df = splitter.train_test_split(test_size=1, val_size=2)
    
    # Prepare features and target
    feature_cols = engineer.get_feature_names()
    X_train, y_train = splitter.split_features_target(train_df, feature_cols)
    X_val, y_val = splitter.split_features_target(val_df, feature_cols)
    X_test, y_test = splitter.split_features_target(test_df, feature_cols)
    
    # Fit XGBoost model
    xgb_model = XGBoostForecaster()
    xgb_model.fit(X_train, y_train, X_val, y_val, tune=False)
    
    # Evaluate
    metrics = xgb_model.evaluate(X_test, y_test)
