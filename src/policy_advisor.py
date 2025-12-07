"""
Policy advisor module for generating recommendations based on forecasts.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional


class PolicyAdvisor:
    """Generate policy recommendations based on crop production forecasts."""
    
    def __init__(self):
        """Initialize PolicyAdvisor."""
        pass
        
    def analyze_forecast(self, historical_data: pd.DataFrame, 
                        forecast_data: pd.DataFrame,
                        crop_name: str) -> Dict:
        """
        Analyze forecast against historical trends to identify risks.
        
        Args:
            historical_data: DataFrame with historical production
            forecast_data: DataFrame with forecasted production
            crop_name: Name of the crop
            
        Returns:
            Dictionary with analysis results
        """
        # Calculate historical baseline (e.g., 5-year average)
        baseline = historical_data['PRODUCTION'].tail(5).mean()
        std_dev = historical_data['PRODUCTION'].tail(5).std()
        
        # Analyze each forecast year
        analysis = []
        
        for _, row in forecast_data.iterrows():
            year = int(row['YEAR'])
            pred = row['PREDICTION']
            
            # Calculate deviation from baseline
            deviation_pct = ((pred - baseline) / baseline) * 100
            
            status = "Normal"
            severity = "Low"
            
            # Define thresholds
            if deviation_pct < -20:
                status = "Shortage Risk"
                severity = "High"
            elif deviation_pct < -10:
                status = "Potential Shortage"
                severity = "Medium"
            elif deviation_pct > 20:
                status = "Oversupply Risk"
                severity = "High"
            elif deviation_pct > 10:
                status = "Potential Oversupply"
                severity = "Medium"
                
            analysis.append({
                'Year': year,
                'Predicted_Production': pred,
                'Baseline': baseline,
                'Deviation_Pct': deviation_pct,
                'Status': status,
                'Severity': severity
            })
            
        return {
            'crop': crop_name,
            'baseline_production': baseline,
            'analysis': analysis
        }
    
    def generate_recommendations(self, analysis_result: Dict) -> List[str]:
        """
        Generate text recommendations based on analysis.
        
        Args:
            analysis_result: Output from analyze_forecast
            
        Returns:
            List of recommendation strings
        """
        crop = analysis_result['crop']
        recs = []
        
        # Check for immediate risks (next year)
        next_year = analysis_result['analysis'][0]
        status = next_year['Status']
        
        header = f"Policy Recommendations for {crop} ({next_year['Year']}):"
        recs.append(header)
        
        if "Shortage" in status:
            recs.append(f"- **ALERT**: Predicted production is {abs(next_year['Deviation_Pct']):.1f}% below baseline.")
            recs.append("- **Action**: Release strategic grain reserves immediately.")
            recs.append("- **Action**: Initiate import protocols to cover the deficit.")
            recs.append("- **Support**: Provide emergency subsidies for irrigation and inputs for the next planting season.")
        elif "Oversupply" in status:
            recs.append(f"- **NOTICE**: Predicted production is {next_year['Deviation_Pct']:.1f}% above baseline.")
            recs.append("- **Action**: Prepare additional storage facilities (silos/warehouses).")
            recs.append("- **Action**: Explore export markets to prevent local price crash.")
            recs.append("- **Support**: Government purchase program to stabilize farmer income.")
        else:
            recs.append(f"- Production is projected to be stable ({next_year['Deviation_Pct']:.1f}% deviation).")
            recs.append("- **Action**: Maintain current support programs.")
            recs.append("- **Monitor**: Continue surveillance of weather and pest conditions.")
            
        # Long term trend
        if len(analysis_result['analysis']) > 1:
            final_year = analysis_result['analysis'][-1]
            trend = "increasing" if final_year['Predicted_Production'] > next_year['Predicted_Production'] else "decreasing"
            recs.append(f"\nLong-term Outlook ({final_year['Year']}): Production is trending {trend}.")
            
        return recs

    def create_policy_brief(self, analysis_result: Dict, filepath: str):
        """
        Save policy brief to text file.
        
        Args:
            analysis_result: Analysis dictionary
            filepath: Path to save file
        """
        recs = self.generate_recommendations(analysis_result)
        
        with open(filepath, 'w') as f:
            f.write("\n".join(recs))
            f.write("\n\nDetailed Forecast Analysis:\n")
            df = pd.DataFrame(analysis_result['analysis'])
            f.write(df.to_string())
            
        print(f"Policy brief saved to {filepath}")

if __name__ == "__main__":
    # Test Policy Advisor
    advisor = PolicyAdvisor()
    
    # Mock data
    hist_df = pd.DataFrame({'PRODUCTION': [100, 105, 102, 108, 110]}) # Mean ~105
    
    # Scenario 1: Shortage
    forecast_shortage = pd.DataFrame({
        'YEAR': [2015, 2016],
        'PREDICTION': [80, 75] # ~24% drop
    })
    
    analysis = advisor.analyze_forecast(hist_df, forecast_shortage, "Maize")
    recs = advisor.generate_recommendations(analysis)
    
    print("\n".join(recs))
