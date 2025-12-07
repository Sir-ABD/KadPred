"""
Data loading and preprocessing module for Kaduna State agricultural data.
"""
import pandas as pd
import numpy as np
from typing import Tuple, List


class DataLoader:
    """Load and preprocess agricultural production data."""
    
    def __init__(self, filepath: str):
        """
        Initialize DataLoader.
        
        Args:
            filepath: Path to the CSV file
        """
        self.filepath = filepath
        self.raw_data = None
        self.cleaned_data = None
        
    def load_data(self) -> pd.DataFrame:
        """Load data from CSV file."""
        self.raw_data = pd.read_csv(self.filepath)
        print(f"Loaded {len(self.raw_data)} records from {self.filepath}")
        return self.raw_data
    
    def standardize_crop_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize crop names to handle inconsistencies.
        
        Args:
            df: DataFrame with CROP column
            
        Returns:
            DataFrame with standardized crop names
        """
        crop_mapping = {
            'Ground nut': 'Groundnut',
            'Yam tuber': 'Yam',
            'Benni seed': 'Benniseed',
            'Soyabeans': 'Soyabean',
            'Okro': 'Okra'
        }
        
        df = df.copy()
        df['CROP'] = df['CROP'].replace(crop_mapping)
        return df
    
    def clean_data(self) -> pd.DataFrame:
        """
        Clean and preprocess the data.
        
        Returns:
            Cleaned DataFrame
        """
        if self.raw_data is None:
            self.load_data()
        
        df = self.raw_data.copy()
        
        # Standardize column names
        df.columns = df.columns.str.strip().str.upper()
        
        # Standardize crop names
        df = self.standardize_crop_names(df)
        
        # Remove rows with missing critical values
        df = df.dropna(subset=['YEAR', 'CROP', 'PRODUCTION'])
        
        # Handle missing AREA PLANTED values
        # For some crops, we'll forward-fill or use median
        df['AREA PLANTED'] = df.groupby('CROP')['AREA PLANTED'].transform(
            lambda x: x.fillna(method='ffill').fillna(method='bfill').fillna(x.median())
        )
        
        # Convert data types
        df['YEAR'] = df['YEAR'].astype(int)
        df['PRODUCTION'] = pd.to_numeric(df['PRODUCTION'], errors='coerce')
        df['AREA PLANTED'] = pd.to_numeric(df['AREA PLANTED'], errors='coerce')
        
        # Remove any remaining NaN values
        df = df.dropna()
        
        # Sort by crop and year
        df = df.sort_values(['CROP', 'YEAR']).reset_index(drop=True)
        
        self.cleaned_data = df
        print(f"Cleaned data: {len(df)} records, {df['CROP'].nunique()} unique crops")
        
        return df
    
    def get_crop_data(self, crop_name: str) -> pd.DataFrame:
        """
        Get data for a specific crop.
        
        Args:
            crop_name: Name of the crop
            
        Returns:
            DataFrame filtered for the specified crop
        """
        if self.cleaned_data is None:
            self.cleaned_data = self.clean_data()
        
        crop_df = self.cleaned_data[self.cleaned_data['CROP'] == crop_name].copy()
        crop_df = crop_df.sort_values('YEAR').reset_index(drop=True)
        
        return crop_df
    
    def get_available_crops(self) -> List[str]:
        """
        Get list of available crops in the dataset.
        
        Returns:
            List of crop names
        """
        if self.cleaned_data is None:
            self.cleaned_data = self.clean_data()
        
        return sorted(self.cleaned_data['CROP'].unique().tolist())
    
    def get_summary_stats(self) -> pd.DataFrame:
        """
        Get summary statistics for each crop.
        
        Returns:
            DataFrame with summary statistics
        """
        if self.cleaned_data is None:
            self.cleaned_data = self.clean_data()
        
        summary = self.cleaned_data.groupby('CROP').agg({
            'PRODUCTION': ['mean', 'std', 'min', 'max'],
            'AREA PLANTED': ['mean', 'std', 'min', 'max'],
            'YEAR': ['min', 'max', 'count']
        }).round(2)
        
        summary.columns = ['_'.join(col).strip() for col in summary.columns.values]
        
        return summary


if __name__ == "__main__":
    # Test the data loader
    loader = DataLoader("Kaduna_State_Agricultural_Production_Data.csv")
    df = loader.clean_data()
    
    print("\nAvailable crops:")
    print(loader.get_available_crops())
    
    print("\nSummary statistics:")
    print(loader.get_summary_stats())
    
    print("\nMaize data sample:")
    maize_df = loader.get_crop_data('Maize')
    print(maize_df.head())
