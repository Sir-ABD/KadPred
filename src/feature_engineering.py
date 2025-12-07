"""
Feature engineering module for time-series forecasting.
"""
import pandas as pd
import numpy as np
from typing import List, Tuple


class FeatureEngineer:
    """Engineer time-series features for crop production forecasting."""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize FeatureEngineer.
        
        Args:
            df: DataFrame with YEAR, PRODUCTION, AREA PLANTED columns
        """
        self.df = df.copy()
        self.features_df = None
        
    def calculate_yield(self) -> pd.DataFrame:
        """
        Calculate yield (production per hectare).
        
        Returns:
            DataFrame with YIELD column added
        """
        df = self.df.copy()
        df['YIELD'] = df['PRODUCTION'] / df['AREA PLANTED']
        # Handle any infinite or very large values
        df['YIELD'] = df['YIELD'].replace([np.inf, -np.inf], np.nan)
        df['YIELD'] = df['YIELD'].fillna(df['YIELD'].median())
        return df
    
    def create_lag_features(self, df: pd.DataFrame, columns: List[str], 
                           lags: List[int]) -> pd.DataFrame:
        """
        Create lagged features for specified columns.
        
        Args:
            df: DataFrame to add lag features to
            columns: List of column names to create lags for
            lags: List of lag periods (e.g., [1, 2, 3])
            
        Returns:
            DataFrame with lag features added
        """
        df = df.copy()
        
        for col in columns:
            for lag in lags:
                df[f'{col}_LAG{lag}'] = df[col].shift(lag)
        
        return df
    
    def create_rolling_features(self, df: pd.DataFrame, columns: List[str],
                               windows: List[int]) -> pd.DataFrame:
        """
        Create rolling window statistics.
        
        Args:
            df: DataFrame to add rolling features to
            columns: List of column names to create rolling stats for
            windows: List of window sizes (e.g., [3, 5])
            
        Returns:
            DataFrame with rolling features added
        """
        df = df.copy()
        
        for col in columns:
            for window in windows:
                df[f'{col}_ROLL_MEAN_{window}'] = df[col].rolling(
                    window=window, min_periods=1
                ).mean()
                df[f'{col}_ROLL_STD_{window}'] = df[col].rolling(
                    window=window, min_periods=1
                ).std()
        
        return df
    
    def create_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create trend-based features.
        
        Args:
            df: DataFrame to add trend features to
            
        Returns:
            DataFrame with trend features added
        """
        df = df.copy()
        
        # Year index (0, 1, 2, ...)
        df['YEAR_INDEX'] = range(len(df))
        
        # Polynomial features
        df['YEAR_INDEX_SQ'] = df['YEAR_INDEX'] ** 2
        
        # Year-over-year change
        df['PRODUCTION_CHANGE'] = df['PRODUCTION'].diff()
        df['PRODUCTION_PCT_CHANGE'] = df['PRODUCTION'].pct_change() * 100
        
        return df
    
    def create_all_features(self, lag_periods: List[int] = [1, 2, 3],
                           rolling_windows: List[int] = [3]) -> pd.DataFrame:
        """
        Create all engineered features.
        
        Args:
            lag_periods: List of lag periods to create
            rolling_windows: List of rolling window sizes
            
        Returns:
            DataFrame with all features
        """
        # Start with yield calculation
        df = self.calculate_yield()
        
        # Create lag features
        lag_columns = ['PRODUCTION', 'AREA PLANTED', 'YIELD']
        df = self.create_lag_features(df, lag_columns, lag_periods)
        
        # Create rolling features
        rolling_columns = ['PRODUCTION', 'YIELD']
        df = self.create_rolling_features(df, rolling_columns, rolling_windows)
        
        # Create trend features
        df = self.create_trend_features(df)
        
        self.features_df = df
        
        return df
    
    def get_feature_names(self, exclude_target: bool = True) -> List[str]:
        """
        Get list of feature column names.
        
        Args:
            exclude_target: Whether to exclude the target variable (PRODUCTION)
            
        Returns:
            List of feature names
        """
        if self.features_df is None:
            raise ValueError("Features not created yet. Call create_all_features() first.")
        
        # Base columns to exclude
        exclude_cols = ['YEAR', 'CROP']
        if exclude_target:
            exclude_cols.append('PRODUCTION')
        
        feature_cols = [col for col in self.features_df.columns 
                       if col not in exclude_cols]
        
        return feature_cols
    
    def prepare_for_modeling(self, target_col: str = 'PRODUCTION',
                            drop_na: bool = True) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target for modeling.
        
        Args:
            target_col: Name of the target column
            drop_na: Whether to drop rows with NaN values
            
        Returns:
            Tuple of (features DataFrame, target Series)
        """
        if self.features_df is None:
            raise ValueError("Features not created yet. Call create_all_features() first.")
        
        df = self.features_df.copy()
        
        if drop_na:
            df = df.dropna()
        
        # Get feature columns
        feature_cols = self.get_feature_names(exclude_target=True)
        
        X = df[feature_cols]
        y = df[target_col]
        
        return X, y


if __name__ == "__main__":
    # Test feature engineering
    from data_loader import DataLoader
    
    loader = DataLoader("Kaduna_State_Agricultural_Production_Data.csv")
    loader.clean_data()
    
    # Get Maize data
    maize_df = loader.get_crop_data('Maize')
    
    # Engineer features
    engineer = FeatureEngineer(maize_df)
    features_df = engineer.create_all_features()
    
    print("Engineered features:")
    print(features_df.head(10))
    
    print("\nFeature columns:")
    print(engineer.get_feature_names())
    
    print("\nPrepared for modeling:")
    X, y = engineer.prepare_for_modeling()
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(X.head())
