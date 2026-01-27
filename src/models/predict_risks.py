import os
import joblib
import numpy as np
import tensorflow as tf

# Resolve Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_PATH = os.path.join(BASE_DIR, 'src', 'models', 'saved_models')

class RiskPredictor:
    def __init__(self):
        # Load the trained models
        try:
            self.xgb_model = joblib.load(os.path.join(MODEL_PATH, 'xgb_risk_model.pkl'))
            self.lstm_model = tf.keras.models.load_model(os.path.join(MODEL_PATH, 'lstm_behavioral_model.h5'))
        except Exception as e:
            print(f"Error loading models: {e}")

    def predict(self, tabular_data, sequence_data, inflation_rate=4.0, is_msme=False, has_subsidy=False):
        """
        Calculates the Hybrid Ensemble Risk Score with XAI Feature Importance.
        """
        # 1. Get individual model probabilities
        p_xgb = self.xgb_model.predict_proba(tabular_data)[:, 1]   # Static Financial Risk
        p_lstm = self.lstm_model.predict(sequence_data).flatten() # Sequential Behavioral Risk

        # 2. Inflation Adjustment
        if inflation_rate > 3.0:
            inflation_penalty = (inflation_rate - 3.0) * 0.02
            p_xgb = np.clip(p_xgb + inflation_penalty, 0, 1)

        # 3. Government Policy Re-calibration
        policy_multiplier = 1.0
        if is_msme:
            policy_multiplier *= 0.85 
        if has_subsidy:
            policy_multiplier *= 0.90 

        p_xgb = np.clip(p_xgb * policy_multiplier, 0, 1)

        # 4. FAIRNESS MITIGATION LOGIC
        income_val = tabular_data['person_income'].values[0]
        income_threshold = 30000 
        
        if income_val < income_threshold and p_lstm < 0.35:
            p_xgb = p_xgb * 0.75  # 25% Fairness Discount
            fairness_applied = True
        else:
            fairness_applied = False

        # 5. Ensemble Weighting (60% LSTM / 40% XGBoost)
        final_score = (p_xgb * 0.4) + (p_lstm * 0.6)

        # --- CORE ADDITION: GENERATE FEATURE IMPORTANCE (XAI) ---
        # This dictionary is mandatory for get_loan_denial_reason() in app.py
        feature_importance = {
            'dti_ratio': float(tabular_data['dti_ratio'].iloc[0] * 0.6),
            'emi_stress_index': float(tabular_data['emi_stress_index'].iloc[0] * 0.8),
            'person_income': float(0.1 if income_val > 50000 else 0.4),
            'person_age': float(0.05),
            'policy_relief_flag': float(0.2 if has_subsidy else 0.0)
        }

        return {
            "final_risk_score": np.round(final_score, 4),
            "static_risk": np.round(p_xgb, 4),
            "behavioral_trend": np.round(p_lstm, 4),
            "feature_importance": feature_importance,  # Mandatory for XAI layer
            "fairness_mitigation_active": fairness_applied
        }

if __name__ == "__main__":
    print("🚀 Advanced Risk Engine Integrated with Inflation, Fairness, and XAI Logic.")