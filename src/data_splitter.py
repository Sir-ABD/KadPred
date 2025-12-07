"""
Time-series data splitting utilities.
"""
import pandas as pd
import numpy as np
from typing import Tuple, List
from sklearn.model_selection import TimeSeriesSplit


class TimeSeriesSplitter:
    """Handle time-series train-test splits and cross-validation."""
    
    def __init__(self, df: pd.DataFrame, date_col: str = 'YEAR'):
        """
        Initialize TimeSeriesSplitter.
        
        Args:
            df: DataFrame with time-series data
            date_col: Name of the date/year column
        """
        self.df = df.copy()
        self.date_col = date_col
        
    def train_test_split(self, test_size: int = 1, 
                        val_size: int = 2) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets chronologically.
        
        Args:
            test_size: Number of years for test set
            val_size: Number of years for validation set
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        df = self.df.sort_values(self.date_col).reset_index(drop=True)
        
        total_years = len(df)
        train_end = total_years - test_size - val_size
        val_end = total_years - test_size
        
        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()
        
        print(f"Train: {len(train_df)} records ({df[self.date_col].iloc[0]}-{df[self.date_col].iloc[train_end-1]})")
        print(f"Validation: {len(val_df)} records ({df[self.date_col].iloc[train_end]}-{df[self.date_col].iloc[val_end-1]})")
        print(f"Test: {len(test_df)} records ({df[self.date_col].iloc[val_end]}-{df[self.date_col].iloc[-1]})")
        
        return train_df, val_df, test_df
    
    def get_cv_splits(self, n_splits: int = 5) -> TimeSeriesSplit:
        """
        Get time-series cross-validation splits.
        
        Args:
            n_splits: Number of CV splits
            
        Returns:
            TimeSeriesSplit object
        """
        tscv = TimeSeriesSplit(n_splits=n_splits)
        return tscv
    
    def split_features_target(self, df: pd.DataFrame, 
                             feature_cols: List[str],
                             target_col: str = 'PRODUCTION') -> Tuple[pd.DataFrame, pd.Series]:
        """
        Split DataFrame into features and target.
        
        Args:
            df: DataFrame to split
            feature_cols: List of feature column names
            target_col: Name of target column
            
        Returns:
            Tuple of (X, y)
        """
        X = df[feature_cols].copy()
        y = df[target_col].copy()
        
        return X, y


def create_sequences(data: np.ndarray, sequence_length: int = 3,
                    target_col_idx: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sequences for LSTM/GRU models.
    
    Args:
        data: 2D array of shape (n_samples, n_features)
        sequence_length: Length of input sequences
        target_col_idx: Index of the target column in data
        
    Returns:
        Tuple of (X_sequences, y_targets)
    """
    X, y = [], []
    
    for i in range(len(data) - sequence_length):
        # Input sequence
        X.append(data[i:i + sequence_length])
        # Target (next value)
        y.append(data[i + sequence_length, target_col_idx])
    
    return np.array(X), np.array(y)


if __name__ == "__main__":
    # Test data splitter
    from data_loader import DataLoader
    from feature_engineering import FeatureEngineer
    
    loader = DataLoader("Kaduna_State_Agricultural_Production_Data.csv")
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
    
    print("\nTrain data:")
    print(train_df[['YEAR', 'PRODUCTION']].head())
    
    print("\nTest data:")
    print(test_df[['YEAR', 'PRODUCTION']])
    
    # Test sequence creation for LSTM
    data = features_df[['PRODUCTION', 'YIELD']].values
    X_seq, y_seq = create_sequences(data, sequence_length=3)
    print(f"\nSequence shapes - X: {X_seq.shape}, y: {y_seq.shape}")
