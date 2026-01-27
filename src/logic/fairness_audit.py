import pandas as pd
import numpy as np
import joblib
import os

# Resolve Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_PATH = os.path.join(BASE_DIR, 'src', 'models', 'saved_models', 'xgb_risk_model.pkl')

def run_fairness_audit(df_test):
    """
    Checks for bias in model predictions to ensure compliance with Fair Lending Laws.
    Validation & Fairness Check.
    """
    # Load Model and Generate Predictions
    model = joblib.load(MODEL_PATH)
    # Use only numeric columns for prediction
    numeric_df = df_test.select_dtypes(include=[np.number]).drop(columns=['loan_status'], errors='ignore')
    preds = model.predict(numeric_df)
    
    df_audit = df_test.copy()
    df_audit['prediction'] = preds

    #  Define a "Protected Attribute"
    # In this dataset, we'll use 'person_income' as a proxy for socio-economic status
    # We check if 'Low Income' people are being unfairly rejected
    income_median = df_audit['person_income'].median()
    df_audit['income_group'] = np.where(df_audit['person_income'] < income_median, 'Low', 'High')

    #  Calculate Rejection Rates
    rejection_rates = df_audit.groupby('income_group')['prediction'].mean()
    
    # Disparate Impact Ratio
    # Ideal ratio is close to 1.0. Below 0.8 suggests potential bias.
    di_ratio = rejection_rates['High'] / rejection_rates['Low'] if rejection_rates['Low'] > 0 else 1.0

    print(f"--- ⚖️ Fairness Audit Results ---")
    print(f"Rejection Rate (High Income): {rejection_rates['High']:.2%}")
    print(f"Rejection Rate (Low Income): {rejection_rates['Low']:.2%}")
    print(f"Disparate Impact Ratio: {di_ratio:.2f}")
    
    if di_ratio < 0.8:
        print("⚠️ Warning: Potential bias detected against Low Income group.")
    else:
        print("✅ Fairness Check Passed: Model meets regulatory parity standards.")
        
    return di_ratio

if __name__ == "__main__":
    print("Fairness Audit Module ready for pre-deployment check.")