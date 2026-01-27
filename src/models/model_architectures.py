import xgboost as xgb

def get_xgboost_model():
    """
    Initializes the XGBoost model for Tabular Risk Prediction.
    Purpose: Static financial assessment and auditability.
    """
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        objective='binary:logistic',
        random_state=42,
        use_label_encoder=False
    )
    return model

import os
# Silence TensorFlow logging (optional, keeps your terminal clean)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

def get_lstm_model(input_shape):
    """
    Initializes the LSTM model for Sequential Behavioral Analysis.
    """
    model = Sequential([
        # shape is (time_steps, features)
        tf.keras.layers.Input(shape=input_shape), 
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model