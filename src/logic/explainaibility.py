import shap
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import os

# Resolve Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_PATH = os.path.join(BASE_DIR, 'src', 'models', 'saved_models', 'xgb_risk_model.pkl')

def generate_shap_explanations(df_sample):
    """
    Implements SHAP for XGBoost to provide Regulatory Explainability.
    Explainability Layer (XAI).
    """
    #  Load the trained XGBoost model
    model = joblib.load(MODEL_PATH)
    
    # Initialize SHAP Explainer
    # We use TreeExplainer specifically for XGBoost models
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(df_sample)
    
    # Create Global Importance Plot
    # This shows which features impact risk the most across all users
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, df_sample, show=False)
    plt.title("Global Feature Importance (XGBoost)")
    
    # Save the plot for the Streamlit Dashboard
    plot_path = os.path.join(BASE_DIR, 'app', 'static', 'shap_summary.png')
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    plt.savefig(plot_path)
    plt.close()
    
    print(f"✅ SHAP Summary Plot saved to {plot_path}")
    return explainer, shap_values

if __name__ == "__main__":
    print("XAI Module initialized for Regulatory Audits.")