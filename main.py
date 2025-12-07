"""
Main execution script for Agricultural Production Forecasting System.
"""
import argparse
import pandas as pd
import os
import sys
import numpy as np
from typing import List

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.data_splitter import TimeSeriesSplitter
from src.models.arima_model import ARIMAForecaster
from src.models.sarimax_model import SARIMAXForecaster
from src.models.xgboost_model import XGBoostForecaster
from src.models.lstm_model import LSTMForecaster
from src.models.gru_model import GRUForecaster
from src.evaluation import ModelEvaluator
from src.visualization import Visualizer
from src.predictor import Predictor
from src.policy_advisor import PolicyAdvisor


def main():
    parser = argparse.ArgumentParser(description="Kaduna State Agricultural Forecasting System")
    
    parser.add_argument('--data', type=str, default='Kaduna_State_Agricultural_Production_Data.csv',
                        help='Path to dataset CSV')
    parser.add_argument('--crop', type=str, required=True,
                        help='Crop to forecast (e.g., Maize, "Sugar cane")')
    parser.add_argument('--model', type=str, default='all',
                        choices=['arima', 'sarimax', 'xgboost', 'lstm', 'gru', 'all'],
                        help='Model to use')
    parser.add_argument('--forecast-years', type=int, default=3,
                        help='Number of years to forecast')
    parser.add_argument('--train', action='store_true',
                        help='Train models before forecasting')
    
    args = parser.parse_args()
    
    # 1. Load Data
    print(f"Loading data from {args.data}...")
    loader = DataLoader(args.data)
    loader.clean_data()
    
    # Check if crop exists
    available_crops = loader.get_available_crops()
    if args.crop not in available_crops:
        print(f"Error: Crop '{args.crop}' not found. Available crops: {available_crops}")
        return

    print(f"\nProcessing data for {args.crop}...")
    crop_df = loader.get_crop_data(args.crop)
    
    # 2. Feature Engineering
    engineer = FeatureEngineer(crop_df)
    features_df = engineer.create_all_features()
    features_df = features_df.dropna()
    
    # 3. Split Data
    splitter = TimeSeriesSplitter(features_df)
    train_df, val_df, test_df = splitter.train_test_split(test_size=1, val_size=2)
    
    # Prepare X, y
    feature_cols = engineer.get_feature_names()
    X_train, y_train = splitter.split_features_target(train_df, feature_cols)
    X_val, y_val = splitter.split_features_target(val_df, feature_cols)
    X_test, y_test = splitter.split_features_target(test_df, feature_cols)
    
    # Initialize Evaluator and Visualizer
    evaluator = ModelEvaluator()
    viz = Visualizer()
    
    models_to_run = [args.model] if args.model != 'all' else ['arima', 'sarimax', 'xgboost', 'lstm', 'gru']
    
    # 4. Train and Evaluate Models
    if args.train:
        print("\n--- Training Models ---")
        
        for model_name in models_to_run:
            print(f"\nTraining {model_name.upper()}...")
            
            try:
                if model_name == 'arima':
                    model = ARIMAForecaster()
                    model.fit(y_train, auto_order=True)
                    metrics = model.evaluate(y_test)
                    model.save_model(f"outputs/models/{args.crop}_{model_name}.pkl")
                    
                elif model_name == 'sarimax':
                    # Prepare exog
                    exog_cols = ['AREA PLANTED'] # Simple exog
                    X_train_exog = X_train[exog_cols]
                    X_test_exog = X_test[exog_cols]
                    
                    model = SARIMAXForecaster()
                    model.fit(y_train, exog=X_train_exog, auto_order=True)
                    metrics = model.evaluate(y_test, exog=X_test_exog)
                    model.save_model(f"outputs/models/{args.crop}_{model_name}.pkl")
                    
                elif model_name == 'xgboost':
                    model = XGBoostForecaster()
                    model.fit(X_train, y_train, X_val, y_val, tune=True)
                    metrics = model.evaluate(X_test, y_test)
                    model.save_model(f"outputs/models/{args.crop}_{model_name}.pkl")
                    
                    # Plot feature importance
                    fi_fig = viz.plot_feature_importance(model.get_feature_importance())
                    fi_fig.write_image(f"outputs/visualizations/{args.crop}_xgboost_importance.png")
                    
                elif model_name in ['lstm', 'gru']:
                    # Prepare sequences
                    # Simplified: using PRODUCTION and AREA PLANTED
                    data_cols = ['PRODUCTION', 'AREA PLANTED']
                    data_train = train_df[data_cols].values
                    data_test = test_df[data_cols].values # Note: this is small for test
                    
                    # Need to combine train+val for proper sequence generation for test
                    # Or just use simple split logic from model class
                    
                    if model_name == 'lstm':
                        model = LSTMForecaster(sequence_length=3, n_features=len(data_cols))
                    else:
                        model = GRUForecaster(sequence_length=3, n_features=len(data_cols))
                        
                    X_seq_train, y_seq_train = model.create_sequences(data_train)
                    
                    # For testing, we need context from train
                    full_data = np.concatenate([data_train, data_test])
                    X_seq_test, y_seq_test = model.create_sequences(full_data)
                    # Take only the test part
                    X_seq_test = X_seq_test[-len(test_df):]
                    y_seq_test = y_seq_test[-len(test_df):]
                    
                    model.fit(X_seq_train, y_seq_train, epochs=50, verbose=0)
                    metrics = model.evaluate(X_seq_test, y_seq_test)
                    model.save_model(f"outputs/models/{args.crop}_{model_name}") # No extension, handled by class
                
                # Calculate metrics using evaluator with actual predictions
                if model_name in ['arima']:
                    preds = model.predict(len(y_test))
                    evaluator.calculate_metrics(y_test, preds, model_name.upper(), args.crop)
                elif model_name == 'sarimax':
                    preds = model.predict(len(y_test), exog=X_test_exog)
                    evaluator.calculate_metrics(y_test, preds, model_name.upper(), args.crop)
                elif model_name == 'xgboost':
                    preds = model.predict(X_test)
                    evaluator.calculate_metrics(y_test, preds, model_name.upper(), args.crop)
                elif model_name in ['lstm', 'gru']:
                    preds = model.predict(X_seq_test)
                    evaluator.calculate_metrics(y_seq_test, preds, model_name.upper(), args.crop)
                

                    
            except Exception as e:
                print(f"Error training {model_name}: {e}")

        # Save comparison
        comp_df = evaluator.get_comparison_table()
        if not comp_df.empty:
            print("\nModel Comparison:")
            print(comp_df)
            comp_df.to_csv(f"outputs/{args.crop}_model_comparison.csv", index=False)
            
            # Plot comparison
            comp_fig = viz.plot_model_comparison(comp_df)
            comp_fig.write_image(f"outputs/visualizations/{args.crop}_model_comparison.png")
        else:
            print("\nNo models were successfully evaluated.")

    # 5. Generate Forecasts
    print(f"\n--- Generating {args.forecast_years}-Year Forecast ---")
    predictor = Predictor()
    advisor = PolicyAdvisor()
    
    # Use best model or specified model
    # If 'all', use best model from training
    selected_model = args.model
    if args.model == 'all' and args.train:
        best_model_info = evaluator.get_best_model(args.crop, 'RMSE')
        if best_model_info:
            selected_model = best_model_info['Model'].lower()
            print(f"Selected best model: {selected_model.upper()}")
        else:
            selected_model = 'arima' # Fallback
    elif args.model == 'all':
        selected_model = 'arima' # Default if not training
        
    try:
        forecast_df = predictor.generate_forecast(
            args.crop, selected_model, 
            years_ahead=args.forecast_years,
            historical_data=crop_df
        )
        
        print("\nForecast Results:")
        print(forecast_df)
        forecast_df.to_csv(f"outputs/predictions/{args.crop}_forecast_{selected_model}.csv", index=False)
        
        # Plot Forecast
        forecast_fig = viz.plot_forecast_interactive(
            crop_df, forecast_df, args.crop, selected_model.upper()
        )
        forecast_fig.write_html(f"outputs/visualizations/{args.crop}_forecast_{selected_model}.html")
        print(f"Forecast plot saved to outputs/visualizations/{args.crop}_forecast_{selected_model}.html")
        
        # 6. Policy Recommendations
        print("\n--- Policy Recommendations ---")
        analysis = advisor.analyze_forecast(crop_df, forecast_df, args.crop)
        advisor.create_policy_brief(analysis, f"outputs/{args.crop}_policy_brief.txt")
        
        recs = advisor.generate_recommendations(analysis)
        for line in recs:
            print(line)
            
    except Exception as e:
        print(f"Error generating forecast: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
