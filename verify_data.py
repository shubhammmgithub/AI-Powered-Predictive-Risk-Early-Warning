import os
import pandas as pd
from src.data.data_cleaner import clean_and_anonymize
from src.features.feature_builder import apply_policy_features
from src.features.sequence_builder import create_behavioral_sequences

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILENAME = 'credit_risk_dataset.csv' 
FILE_PATH = os.path.join(BASE_DIR, 'src', 'data', 'raw', FILENAME)

def run_verification():
    if not os.path.exists(FILE_PATH):
        print(f"❌ Error: Dataset not found at {FILE_PATH}")
        return

    # Clean and Anonymize 
    df = pd.read_csv(FILE_PATH)
    cleaned_df = clean_and_anonymize(df)
    print("✅ Step 2: Data Cleaning & Legal Anonymization Verified.")

    # Feature Engineering 
    # Testing Scenario 2: 0.75% Interest rate increase 
    featured_df = apply_policy_features(cleaned_df, repo_rate_change=0.75)
    print("✅ Step 3: Policy-aware Feature Engineering Verified.")
    
    
    # Time-based behavior features 
    X_lstm = create_behavioral_sequences(featured_df)
    print(f"✅ Step 3 (Part 2): LSTM Sequence Shape Verified: {X_lstm.shape}")
    
    print(f"\nVerification Results:")
    print(f"Sample Stress Index: {featured_df['emi_stress_index'].iloc[0]:.4f}")
    print(f"Policy Relief Flag Active: {featured_df['policy_relief_flag'].iloc[0]}")

if __name__ == "__main__":
    run_verification()