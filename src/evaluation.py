"""
Evaluation framework for comparing crop production forecasting models.
"""
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, List, Any
import matplotlib.pyplot as plt
import seaborn as sns


class ModelEvaluator:
    """Evaluate and compare multiple forecasting models."""
    
    def __init__(self):
        """Initialize ModelEvaluator."""
        self.results = []
        
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                         model_name: str, crop_name: str) -> Dict[str, Any]:
        """
        Calculate evaluation metrics for a single model.
        
        Args:
            y_true: Actual values
            y_pred: Predicted values
            model_name: Name of the model
            crop_name: Name of the crop
            
        Returns:
            Dictionary of metrics
        """
        # Ensure inputs are numpy arrays
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        
        # Handle division by zero for MAPE
        with np.errstate(divide='ignore', invalid='ignore'):
            mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
            if np.isinf(mape) or np.isnan(mape):
                mape = np.nan
                
        r2 = r2_score(y_true, y_pred)
        
        metrics = {
            'Model': model_name,
            'Crop': crop_name,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'R2': r2
        }
        
        self.results.append(metrics)
        return metrics
    
    def get_comparison_table(self) -> pd.DataFrame:
        """
        Get comparison table of all evaluated models.
        
        Returns:
            DataFrame with model metrics
        """
        if not self.results:
            return pd.DataFrame()
            
        df = pd.DataFrame(self.results)
        return df.sort_values(['Crop', 'RMSE'])
    
    def get_best_model(self, crop_name: str, metric: str = 'RMSE') -> Dict[str, Any]:
        """
        Get the best performing model for a specific crop.
        
        Args:
            crop_name: Name of the crop
            metric: Metric to minimize (RMSE, MAE, MAPE) or maximize (R2)
            
        Returns:
            Dictionary of best model metrics
        """
        df = self.get_comparison_table()
        if df.empty:
            return {}
            
        crop_df = df[df['Crop'] == crop_name]
        if crop_df.empty:
            return {}
            
        if metric == 'R2':
            best_row = crop_df.loc[crop_df[metric].idxmax()]
        else:
            best_row = crop_df.loc[crop_df[metric].idxmin()]
            
        return best_row.to_dict()

    def clear_results(self):
        """Clear stored results."""
        self.results = []

if __name__ == "__main__":
    # Test Evaluator
    evaluator = ModelEvaluator()
    
    # Simulate data
    y_true = [100, 110, 105, 115, 120]
    y_pred_arima = [102, 108, 106, 112, 118]
    y_pred_xgb = [101, 109, 104, 116, 121]
    
    evaluator.calculate_metrics(y_true, y_pred_arima, "ARIMA", "Maize")
    evaluator.calculate_metrics(y_true, y_pred_xgb, "XGBoost", "Maize")
    
    print("Comparison Table:")
    print(evaluator.get_comparison_table())
    
    print("\nBest Model for Maize (RMSE):")
    print(evaluator.get_best_model("Maize", "RMSE"))
