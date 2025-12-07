"""
LSTM model implementation for crop production forecasting.
"""
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
from typing import Tuple, Optional, Dict
import warnings
warnings.filterwarnings('ignore')


class LSTMForecaster:
    """LSTM model for time-series forecasting."""
    
    def __init__(self, sequence_length: int = 3, n_features: int = 1):
        """
        Initialize LSTM forecaster.
        
        Args:
            sequence_length: Length of input sequences
            n_features: Number of features per timestep
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.history = None
        
    def create_sequences(self, data: np.ndarray, 
                        target_col_idx: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM input.
        
        Args:
            data: 2D array of shape (n_samples, n_features)
            target_col_idx: Index of target column in data
            
        Returns:
            Tuple of (X_sequences, y_targets)
        """
        X, y = [], []
        
        for i in range(len(data) - self.sequence_length):
            X.append(data[i:i + self.sequence_length])
            y.append(data[i + self.sequence_length, target_col_idx])
        
        return np.array(X), np.array(y)
    
    def build_model(self, lstm_units: list = [64, 32], 
                   dropout_rate: float = 0.2,
                   learning_rate: float = 0.001) -> Sequential:
        """
        Build LSTM model architecture.
        
        Args:
            lstm_units: List of units for each LSTM layer
            dropout_rate: Dropout rate for regularization
            learning_rate: Learning rate for optimizer
            
        Returns:
            Compiled Keras Sequential model
        """
        model = Sequential()
        
        # First LSTM layer
        model.add(LSTM(
            lstm_units[0],
            return_sequences=len(lstm_units) > 1,
            input_shape=(self.sequence_length, self.n_features)
        ))
        model.add(Dropout(dropout_rate))
        
        # Additional LSTM layers
        for i in range(1, len(lstm_units)):
            return_seq = i < len(lstm_units) - 1
            model.add(LSTM(lstm_units[i], return_sequences=return_seq))
            model.add(Dropout(dropout_rate))
        
        # Output layer
        model.add(Dense(1))
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        return model
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None,
            epochs: int = 100,
            batch_size: int = 8,
            verbose: int = 1) -> 'LSTMForecaster':
        """
        Fit LSTM model to training data.
        
        Args:
            X_train: Training sequences (n_samples, sequence_length, n_features)
            y_train: Training targets
            X_val: Validation sequences (optional)
            y_val: Validation targets (optional)
            epochs: Number of training epochs
            batch_size: Batch size for training
            verbose: Verbosity level
            
        Returns:
            Self
        """
        print("Building LSTM model...")
        
        # Build model
        self.model = self.build_model()
        
        print(self.model.summary())
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            )
        ]
        
        # Prepare validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        # Train model
        print("\nTraining LSTM model...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        print("Model trained successfully!")
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input sequences (n_samples, sequence_length, n_features)
            
        Returns:
            Array of predictions
        """
        if self.model is None:
            raise ValueError("Model not fitted yet. Call fit() first.")
        
        predictions = self.model.predict(X, verbose=0)
        
        return predictions.flatten()
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evaluate model on test data.
        
        Args:
            X_test: Test sequences
            y_test: Test targets
            
        Returns:
            Dictionary of evaluation metrics
        """
        predictions = self.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
        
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
    
    def get_training_history(self) -> pd.DataFrame:
        """
        Get training history as DataFrame.
        
        Returns:
            DataFrame with training metrics
        """
        if self.history is None:
            raise ValueError("Model not trained yet.")
        
        return pd.DataFrame(self.history.history)
    
    def save_model(self, filepath: str):
        """Save fitted model to file."""
        if self.model is None:
            raise ValueError("No fitted model to save.")
        
        # Save Keras model
        self.model.save(f"{filepath}_keras.h5")
        
        # Save metadata
        joblib.dump({
            'sequence_length': self.sequence_length,
            'n_features': self.n_features,
            'scaler_X': self.scaler_X,
            'scaler_y': self.scaler_y
        }, f"{filepath}_metadata.pkl")
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load fitted model from file."""
        # Load Keras model
        self.model = keras.models.load_model(f"{filepath}_keras.h5")
        
        # Load metadata
        metadata = joblib.load(f"{filepath}_metadata.pkl")
        self.sequence_length = metadata['sequence_length']
        self.n_features = metadata['n_features']
        self.scaler_X = metadata['scaler_X']
        self.scaler_y = metadata['scaler_y']
        
        print(f"Model loaded from {filepath}")


if __name__ == "__main__":
    # Test LSTM model
    import sys
    sys.path.append('..')
    from data_loader import DataLoader
    from feature_engineering import FeatureEngineer
    
    loader = DataLoader("../Kaduna_State_Agricultural_Production_Data.csv")
    loader.clean_data()
    
    # Get Maize data
    maize_df = loader.get_crop_data('Maize')
    
    # Prepare simple features for LSTM
    data = maize_df[['PRODUCTION', 'AREA PLANTED']].values
    
    # Create LSTM forecaster
    lstm = LSTMForecaster(sequence_length=3, n_features=2)
    
    # Create sequences
    X, y = lstm.create_sequences(data, target_col_idx=0)
    
    # Split data
    train_size = int(0.8 * len(X))
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    
    # Fit model
    lstm.fit(X_train, y_train, X_test, y_test, epochs=50, batch_size=4)
    
    # Evaluate
    metrics = lstm.evaluate(X_test, y_test)
