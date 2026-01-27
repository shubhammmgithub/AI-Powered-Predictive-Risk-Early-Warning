import numpy as np
import pandas as pd
import os

def get_loan_denial_reason(user_features, impacts):
    """
    Analyzes feature impacts (SHAP/LIME) to provide a human-readable 
    legal justification for the risk decision.
    """
    reasons = []
    
    # Validation Check: Ensure impacts data exists to prevent frontend errors
    if not impacts:
        return ["Insufficient data for granular reasoning."]

    # XAI Logic: Sort factors by their mathematical contribution to risk
    sorted_factors = sorted(impacts.items(), key=lambda x: x[1], reverse=True)
    
    # Regulatory Mapping: Translate technical features to banking terminology
    for factor, score in sorted_factors:
        if factor == 'emi_stress_index':
            reasons.append("High financial stress due to macro policy/interest rate hikes.")
        elif factor == 'dti_ratio':
            reasons.append("High debt-to-income ratio indicates potential over-leverage.")
        elif factor == 'person_income':
            reasons.append("Annual income level is insufficient for the requested loan amount.")
        elif factor == 'person_age':
            reasons.append("Demographic profile suggests higher historical default correlation.")
        elif factor == 'person_emp_length':
            reasons.append("Short employment history indicates low income stability.")
        elif factor == 'cb_person_cred_hist_length':
            reasons.append("Insufficient credit history length for high-value approval.")
        elif factor == 'policy_relief_flag':
            reasons.append("Eligibility for relief programs partially mitigates risk but does not override current stress.")

        #  Regulatory Clarity: Limit to top 2 primary reasons per Scenario 3 requirements
        if len(reasons) >= 2: 
            break
            
    return reasons

if __name__ == "__main__":
    print("Reasoning Engine online for individual audit requests.")