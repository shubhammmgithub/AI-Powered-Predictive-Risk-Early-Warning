import numpy as np

def create_behavioral_sequences(df, time_steps=6):
    """
    Transforms flat tabular data into 3D sequences for LSTM.
    Time-based behavior features.
    """
    sequences = []
    # We use 'emi_stress_index' and 'dti_ratio' as our temporal features
    # These represent the borrower's evolving financial pressure
    feature_cols = ['emi_stress_index', 'dti_ratio']
    data = df[feature_cols].values
    
    for i in range(len(data)):
        # Logic: We simulate a 6-month window leading up to the current state.
        # This allows the LSTM to detect 'spending instability'.
        current_state = data[i]
        
        # We generate a sequence where the stress index slightly fluctuates 
        # to simulate real-world transaction logs.
        sequence = []
        for t in range(time_steps):
            # Simulate historical states (t=0 is 5 months ago, t=5 is today)
            noise = np.random.normal(0, 0.01, size=current_state.shape)
            historical_step = current_state * (0.9 + (t * 0.02)) + noise
            sequence.append(historical_step)
            
        sequences.append(sequence)
        
    return np.array(sequences)

if __name__ == "__main__":
    print("Sequence builder logic initialized for LSTM input transformation.")