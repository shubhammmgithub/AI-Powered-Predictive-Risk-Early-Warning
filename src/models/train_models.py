import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from src.data.data_processor import get_processed_data
from src.models.model_architectures import get_xgboost_model, get_lstm_model

# Resolve Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, 'src', 'data', 'raw', 'credit_risk_dataset.csv')
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'src', 'models', 'saved_models')

# Create save directory if not exists
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

def train_hybrid_system():
    # 1. Load Processed Data
    print(" Loading and processing data...")
    df_tabular, X_lstm = get_processed_data(DATA_PATH, repo_rate_change=0.75)
    y = df_tabular['loan_status'].values # Target variable
    
    # 2. Split Data for Validation
    # Tabular split for XGBoost
    X_tab_train, X_tab_test, y_train, y_test = train_test_split(
        df_tabular.drop(columns=['loan_status']), y, test_size=0.2, random_state=42
    )
    # Sequential split for LSTM
    X_seq_train, X_seq_test, _, _ = train_test_split(X_lstm, y, test_size=0.2, random_state=42)

    # 3. Train XGBoost (Tabular Risk)
    print(" Training XGBoost Model...")
    xgb_model = get_xgboost_model()
    # We drop non-numeric columns for XGBoost
    xgb_model.fit(X_tab_train.select_dtypes(include=[np.number]), y_train)
    joblib.dump(xgb_model, os.path.join(MODEL_SAVE_PATH, 'xgb_risk_model.pkl'))

    # 4. Train LSTM (Behavioral Risk)
    print(" Training LSTM Model...")
    lstm_model = get_lstm_model(input_shape=(X_lstm.shape[1], X_lstm.shape[2]))
    lstm_model.fit(X_seq_train, y_train, epochs=5, batch_size=32, verbose=1)
    lstm_model.save(os.path.join(MODEL_SAVE_PATH, 'lstm_behavioral_model.h5'))

    print(f" Training Complete! Models saved in: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train_hybrid_system()