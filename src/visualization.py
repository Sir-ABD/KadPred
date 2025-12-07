"""
Visualization utilities for agricultural forecasting.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import List, Dict, Optional, Tuple


class Visualizer:
    """Create static and interactive visualizations for forecasting results."""
    
    def __init__(self, style: str = 'seaborn-v0_8'):
        """
        Initialize Visualizer.
        
        Args:
            style: Matplotlib style to use
        """
        plt.style.use(style)
        
    def plot_actual_vs_predicted_static(self, y_true: pd.Series, y_pred: pd.Series, 
                                       title: str, save_path: Optional[str] = None):
        """
        Create static plot of actual vs predicted values.
        
        Args:
            y_true: Series of actual values with datetime/year index
            y_pred: Series of predicted values with datetime/year index
            title: Plot title
            save_path: Path to save the plot image
        """
        plt.figure(figsize=(12, 6))
        plt.plot(y_true.index, y_true.values, label='Actual', marker='o')
        plt.plot(y_pred.index, y_pred.values, label='Predicted', marker='x', linestyle='--')
        
        plt.title(title)
        plt.xlabel('Year')
        plt.ylabel('Production (Tonnes)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        else:
            plt.show()
        plt.close()

    def plot_forecast_interactive(self, historical_data: pd.DataFrame, 
                                 forecast_data: pd.DataFrame,
                                 crop_name: str,
                                 model_name: str) -> go.Figure:
        """
        Create interactive forecast plot using Plotly.
        
        Args:
            historical_data: DataFrame with YEAR and PRODUCTION
            forecast_data: DataFrame with YEAR, PREDICTION, LOWER_BOUND, UPPER_BOUND
            crop_name: Name of the crop
            model_name: Name of the model
            
        Returns:
            Plotly Figure object
        """
        fig = go.Figure()
        
        # Historical Data
        fig.add_trace(go.Scatter(
            x=historical_data['YEAR'],
            y=historical_data['PRODUCTION'],
            name='Historical',
            mode='lines+markers',
            line=dict(color='blue')
        ))
        
        # Forecast
        fig.add_trace(go.Scatter(
            x=forecast_data['YEAR'],
            y=forecast_data['PREDICTION'],
            name=f'Forecast ({model_name})',
            mode='lines+markers',
            line=dict(color='red', dash='dash')
        ))
        
        # Confidence Intervals (if available)
        if 'LOWER_BOUND' in forecast_data.columns and 'UPPER_BOUND' in forecast_data.columns:
            fig.add_trace(go.Scatter(
                x=pd.concat([forecast_data['YEAR'], forecast_data['YEAR'][::-1]]),
                y=pd.concat([forecast_data['UPPER_BOUND'], forecast_data['LOWER_BOUND'][::-1]]),
                fill='toself',
                fillcolor='rgba(255, 0, 0, 0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                hoverinfo="skip",
                showlegend=True,
                name='95% Confidence Interval'
            ))
            
        fig.update_layout(
            title=f'{crop_name} Production Forecast - {model_name}',
            xaxis_title='Year',
            yaxis_title='Production (Tonnes)',
            template='plotly_white',
            hovermode='x unified'
        )
        
        return fig

    def plot_model_comparison(self, comparison_df: pd.DataFrame, metric: str = 'RMSE') -> go.Figure:
        """
        Create bar chart comparing model performance.
        
        Args:
            comparison_df: DataFrame from ModelEvaluator
            metric: Metric to compare
            
        Returns:
            Plotly Figure object
        """
        fig = px.bar(
            comparison_df,
            x='Model',
            y=metric,
            color='Crop',
            barmode='group',
            title=f'Model Comparison by {metric}',
            template='plotly_white'
        )
        
        return fig
    
    def plot_feature_importance(self, importance_df: pd.DataFrame, 
                               top_n: int = 10) -> go.Figure:
        """
        Plot feature importance.
        
        Args:
            importance_df: DataFrame with 'feature' and 'importance' columns
            top_n: Number of top features to show
            
        Returns:
            Plotly Figure object
        """
        df = importance_df.head(top_n).sort_values('importance', ascending=True)
        
        fig = px.bar(
            df,
            x='importance',
            y='feature',
            orientation='h',
            title=f'Top {top_n} Feature Importance',
            template='plotly_white'
        )
        
        return fig

if __name__ == "__main__":
    # Test Visualizer
    viz = Visualizer()
    
    # Mock data
    hist_df = pd.DataFrame({
        'YEAR': [2010, 2011, 2012, 2013, 2014],
        'PRODUCTION': [100, 110, 105, 120, 125]
    })
    
    forecast_df = pd.DataFrame({
        'YEAR': [2015, 2016, 2017],
        'PREDICTION': [130, 135, 140],
        'LOWER_BOUND': [120, 125, 130],
        'UPPER_BOUND': [140, 145, 150]
    })
    
    fig = viz.plot_forecast_interactive(hist_df, forecast_df, "Maize", "ARIMA")
    # fig.show() # Uncomment to see plot in notebook/browser
    print("Interactive forecast plot created.")
