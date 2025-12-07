"""
ARIMA model implementation for crop production forecasting.
"""
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from pmdarima import auto_arima
import joblib
from typing import Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class ARIMAForecaster:
    """ARIMA model for time-series forecasting."""
    
    def __init__(self, order: Optional[Tuple[int, int, int]] = None):
        """
        Initialize ARIMA forecaster.
        
        Args:
            order: ARIMA order (p, d, q). If None, will use auto_arima
        """
        self.order = order
        self.model = None
        self.fitted_model = None
        self.auto_order = None
        
    def check_stationarity(self, series: pd.Series, significance_level: float = 0.05) -> bool:
        """
        Check if time series is stationary using Augmented Dickey-Fuller test.
        
        Args:
            series: Time series data
            significance_level: Significance level for ADF test
            
        Returns:
            True if stationary, False otherwise
        """
        result = adfuller(series.dropna())
        p_value = result[1]
        
        is_stationary = p_value < significance_level
        
        print(f"ADF Statistic: {result[0]:.4f}")
        print(f"p-value: {p_value:.4f}")
        print(f"Stationary: {is_stationary}")
        
        return is_stationary
    
    def find_best_order(self, train_data: pd.Series, seasonal: bool = False) -> Tuple[int, int, int]:
        """
        Find best ARIMA order using auto_arima.
        
        Args:
            train_data: Training time series
            seasonal: Whether to use seasonal ARIMA
            
        Returns:
            Best order (p, d, q)
        """
        print("Finding best ARIMA order...")
        
        auto_model = auto_arima(
            train_data,
            start_p=0, start_q=0,
            max_p=5, max_q=5,
            d=None,  # Let auto_arima determine d
            seasonal=seasonal,
            stepwise=True,
            suppress_warnings=True,
            error_action='ignore',
            trace=True
        )
        
        self.auto_order = auto_model.order
        print(f"Best order: {self.auto_order}")
        
        return self.auto_order
    
    def fit(self, train_data: pd.Series, auto_order: bool = True) -> 'ARIMAForecaster':
        """
        Fit ARIMA model to training data.
        
        Args:
            train_data: Training time series
            auto_order: Whether to automatically find best order
            
        Returns:
            Self
        """
        if auto_order and self.order is None:
            self.order = self.find_best_order(train_data)
        elif self.order is None:
            self.order = (1, 1, 1)  # Default order
        
        print(f"\nFitting ARIMA{self.order} model...")
        
        self.model = ARIMA(train_data, order=self.order)
        self.fitted_model = self.model.fit()
        
        print("Model fitted successfully!")
        print(self.fitted_model.summary())
        
        return self
    
    def predict(self, steps: int = 1) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            steps: Number of steps ahead to forecast
            
        Returns:
            Array of predictions
        """
        if self.fitted_model is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        forecast = self.fitted_model.forecast(steps=steps)
        
        return forecast
    
    def predict_with_confidence(self, steps: int = 1, 
                               alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Make predictions with confidence intervals.
        
        Args:
            steps: Number of steps ahead to forecast
            alpha: Significance level for confidence intervals
            
        Returns:
            Tuple of (predictions, lower_bound, upper_bound)
        """
        if self.fitted_model is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        forecast_result = self.fitted_model.get_forecast(steps=steps)
        predictions = forecast_result.predicted_mean
        conf_int = forecast_result.conf_int(alpha=alpha)
        
        lower_bound = conf_int.iloc[:, 0]
        upper_bound = conf_int.iloc[:, 1]
        
        return predictions.values, lower_bound.values, upper_bound.values
    
    def evaluate(self, test_data: pd.Series) -> dict:
        """
        Evaluate model on test data.
        
        Args:
            test_data: Test time series
            
        Returns:
            Dictionary of evaluation metrics
        """
        predictions = self.predict(steps=len(test_data))
        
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
            'order': self.order
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load fitted model from file."""
        data = joblib.load(filepath)
        self.fitted_model = data['fitted_model']
        self.order = data['order']
        print(f"Model loaded from {filepath}")


if __name__ == "__main__":
    # Test ARIMA model
    import sys
    sys.path.append('..')
    from data_loader import DataLoader
    
    loader = DataLoader("../Kaduna_State_Agricultural_Production_Data.csv")
    loader.clean_data()
    
    # Get Maize data
    maize_df = loader.get_crop_data('Maize')
    production = maize_df['PRODUCTION']
    
    # Split data
    train = production[:-3]
    test = production[-3:]
    
    # Fit ARIMA model
    arima = ARIMAForecaster()
    arima.check_stationarity(train)
    arima.fit(train, auto_order=True)
    
    # Evaluate
    metrics = arima.evaluate(test)
    
    # Forecast with confidence intervals
    pred, lower, upper = arima.predict_with_confidence(steps=3)
    print(f"\nForecast: {pred}")
    print(f"95% CI: [{lower}, {upper}]")
