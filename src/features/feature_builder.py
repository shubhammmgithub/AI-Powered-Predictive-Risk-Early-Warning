import pandas as pd

def apply_policy_features(df, repo_rate_change=0.0, is_moratorium_active=False):
    """
    Feature Engineering with Policy Integration.
    """
    # 1. Calculate Debt-to-Income (DTI) Ratio 
    # Standard risk metric for credit modeling
    df['dti_ratio'] = df['loan_amnt'] / df['person_income']
    
    # 2. Calculate EMI Stress Index 
    # Logic: Current Rate / Base Rate (Assume 6.5 as base)
    base_rate = 6.5
    current_rate = base_rate + repo_rate_change
    df['emi_stress_index'] = df['dti_ratio'] * (current_rate / base_rate)
    
    # 3. Add Policy Effect Flags 
    # Helps the model identify regulatory protections 
    df['policy_relief_flag'] = 1 if is_moratorium_active else 0
    
    # 4. Risk Re-calibration for Moratoriums 
    if is_moratorium_active:
        df['emi_stress_index'] = df['emi_stress_index'] * 0.8  # Reduce stress by 20%
        
    return df