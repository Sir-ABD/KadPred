"""
SARIMAX model implementation for crop production forecasting.
"""
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from pmdarima import auto_arima
import joblib
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class SARIMAXForecaster:
    """SARIMAX model for time-series forecasting with exogenous variables."""
    
    def __init__(self, order: Optional[Tuple[int, int, int]] = None,
                 seasonal_order: Optional[Tuple[int, int, int, int]] = None):
        """
        Initialize SARIMAX forecaster.
        
        Args:
            order: ARIMA order (p, d, q)
            seasonal_order: Seasonal order (P, D, Q, s)
        """
        self.order = order
        self.seasonal_order = seasonal_order
        self.model = None
        self.fitted_model = None
        
    def find_best_order(self, train_data: pd.Series, 
                       exog: Optional[pd.DataFrame] = None,
                       seasonal: bool = True,
                       m: int = 1) -> Tuple:
        """
        Find best SARIMAX order using auto_arima.
        
        Args:
            train_data: Training time series
            exog: Exogenous variables
            seasonal: Whether to use seasonal component
            m: Seasonal period
            
        Returns:
            Tuple of (order, seasonal_order)
        """
        print("Finding best SARIMAX order...")
        
        auto_model = auto_arima(
            train_data,
            exogenous=exog,
            start_p=0, start_q=0,
            max_p=3, max_q=3,
            start_P=0, start_Q=0,
            max_P=2, max_Q=2,
            m=m,
            seasonal=seasonal,
            d=None,
            D=None,
            stepwise=True,
            suppress_warnings=True,
            error_action='ignore',
            trace=True
        )
        
        self.order = auto_model.order
        self.seasonal_order = auto_model.seasonal_order
        
        print(f"Best order: {self.order}")
        print(f"Best seasonal order: {self.seasonal_order}")
        
        return self.order, self.seasonal_order
    
    def fit(self, train_data: pd.Series, 
            exog: Optional[pd.DataFrame] = None,
            auto_order: bool = True) -> 'SARIMAXForecaster':
        """
        Fit SARIMAX model to training data.
        
        Args:
            train_data: Training time series
            exog: Exogenous variables (e.g., AREA PLANTED)
            auto_order: Whether to automatically find best order
            
        Returns:
            Self
        """
        if auto_order and (self.order is None or self.seasonal_order is None):
            self.order, self.seasonal_order = self.find_best_order(
                train_data, exog=exog
            )
        elif self.order is None:
            self.order = (1, 1, 1)
            self.seasonal_order = (0, 0, 0, 0)
        
        print(f"\nFitting SARIMAX{self.order}x{self.seasonal_order} model...")
        
        self.model = SARIMAX(
            train_data,
            exog=exog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        
        self.fitted_model = self.model.fit(disp=False)
        
        print("Model fitted successfully!")
        print(self.fitted_model.summary())
        
        return self
    
    def predict(self, steps: int = 1, 
                exog: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            steps: Number of steps ahead to forecast
            exog: Exogenous variables for forecast period
            
        Returns:
            Array of predictions
        """
        if self.fitted_model is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        forecast = self.fitted_model.forecast(steps=steps, exog=exog)
        
        return forecast.values
    
    def predict_with_confidence(self, steps: int = 1,
                               exog: Optional[pd.DataFrame] = None,
                               alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Make predictions with confidence intervals.
        
        Args:
            steps: Number of steps ahead to forecast
            exog: Exogenous variables for forecast period
            alpha: Significance level for confidence intervals
            
        Returns:
            Tuple of (predictions, lower_bound, upper_bound)
        """
        if self.fitted_model is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        forecast_result = self.fitted_model.get_forecast(steps=steps, exog=exog)
        predictions = forecast_result.predicted_mean
        conf_int = forecast_result.conf_int(alpha=alpha)
        
        lower_bound = conf_int.iloc[:, 0]
        upper_bound = conf_int.iloc[:, 1]
        
        return predictions.values, lower_bound.values, upper_bound.values
    
    def evaluate(self, test_data: pd.Series,
                exog: Optional[pd.DataFrame] = None) -> dict:
        """
        Evaluate model on test data.
        
        Args:
            test_data: Test time series
            exog: Exogenous variables for test period
            
        Returns:
            Dictionary of evaluation metrics
        """
        predictions = self.predict(steps=len(test_data), exog=exog)
        
        from sklearn.metrics import mean_squared_error, mean_absolute_error
        
        rmse = np.sqrt(mean_squared_error(test_data, predictions))
        mae = mean_absolute_error(test_data, predictions)
        mape = np.mean(np.abs((test_data - predictions) / test_data)) * 100
        
        metrics = {
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape
        }
        
        print(f"\nModel Evaluation:")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAE: {mae:.2f}")
        print(f"MAPE: {mape:.2f}%")
        
        return metrics
    
    def save_model(self, filepath: str):
        """Save fitted model to file."""
        if self.fitted_model is None:
            raise ValueError("No fitted model to save.")
        
        joblib.dump({
            'fitted_model': self.fitted_model,
            'order': self.order,
            'seasonal_order': self.seasonal_order
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load fitted model from file."""
        data = joblib.load(filepath)
        self.fitted_model = data['fitted_model']
        self.order = data['order']
        self.seasonal_order = data['seasonal_order']
        print(f"Model loaded from {filepath}")


if __name__ == "__main__":
    # Test SARIMAX model
    import sys
    sys.path.append('..')
    from data_loader import DataLoader
    
    loader = DataLoader("../Kaduna_State_Agricultural_Production_Data.csv")
    loader.clean_data()
    
    # Get Maize data
    maize_df = loader.get_crop_data('Maize')
    
    # Prepare data
    production = maize_df['PRODUCTION']
    area_planted = maize_df[['AREA PLANTED']]
    
    # Split data
    train_prod = production[:-3]
    test_prod = production[-3:]
    train_exog = area_planted.iloc[:-3]
    test_exog = area_planted.iloc[-3:]
    
    # Fit SARIMAX model
    sarimax = SARIMAXForecaster()
    sarimax.fit(train_prod, exog=train_exog, auto_order=True)
    
    # Evaluate
    metrics = sarimax.evaluate(test_prod, exog=test_exog)
    
    # Forecast
    pred, lower, upper = sarimax.predict_with_confidence(steps=3, exog=test_exog)
    print(f"\nForecast: {pred}")
