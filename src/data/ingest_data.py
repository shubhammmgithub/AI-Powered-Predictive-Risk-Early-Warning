import pandas as pd
import json

def ingest_all_data(csv_path, policy_path):
    # Loading the Primary Financial Data
    df = pd.read_csv(csv_path)
    
    # Loading Policy Data 
    with open(policy_path, 'r') as f:
        policy = json.load(f)
    
    # Augment with Policy Features
    df['current_repo_rate'] = policy['repo_rate']['current']
    df['inflation_indicator'] = policy['inflation_rate']
    
    # Preliminary Cleaning 
    df = df.dropna()
    
    print(f"Dataset successfully integrated with {len(df)} records and policy context.")
    return df

