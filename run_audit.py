import pandas as pd
import os
from src.data.data_processor import get_processed_data
from src.logic.fairness_audit import run_fairness_audit

# Path to your cleaned data
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'src', 'data', 'raw', 'credit_risk_dataset.csv')

def start_validation():
    print("⚖️ Starting Regulatory Fairness Audit...")
    
    #  Get the data
    df_tabular, _ = get_processed_data(DATA_PATH)
    
    #  Run the audit
    run_fairness_audit(df_tabular)

if __name__ == "__main__":
    start_validation()