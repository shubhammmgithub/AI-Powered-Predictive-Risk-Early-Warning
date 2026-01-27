import pandas as pd
import os
from src.data.data_cleaner import clean_and_anonymize
from src.features.feature_builder import apply_policy_features
from src.features.sequence_builder import create_behavioral_sequences

def get_processed_data(file_path, repo_rate_change=0.0):
    """
    The main orchestrator that returns both Tabular and Sequential data.
    """
    # Load raw data
    df = pd.read_csv(file_path)
    
    #  Clean and Anonymize 
    df_cleaned = clean_and_anonymize(df)
    
    # Feature Engineering 
    df_featured = apply_policy_features(df_cleaned, repo_rate_change=repo_rate_change)
    
    # Create Behavioral Sequences 
    # This prepares the 3D data for the LSTM model
    X_lstm = create_behavioral_sequences(df_featured)
    
    # Return both for the Hybrid Model approach
    return df_featured, X_lstm

if __name__ == "__main__":
    print("Data Processor module ready to fuel Model Training.")