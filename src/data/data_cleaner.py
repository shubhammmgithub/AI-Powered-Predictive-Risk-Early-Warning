import pandas as pd

def clean_and_anonymize(df):
    #  Legal Anonymization
    pii_cols = ['name', 'customer_id', 'ssn', 'address'] # Example PII
    df = df.drop(columns=[c for c in pii_cols if c in df.columns])
    
    # Outlier Treatment (Specific to Kaggle Credit Risk Dataset)
    # In the Kaggle set, some ages are > 100 and employment lengths are > 100.
    df = df[df['person_age'] < 100]
    df = df[df['person_emp_length'] < 60] # Assume max 60 years of work
    
    #Missing Value Handling
    # Impute missing interest rates and employment length with the median
    df['loan_int_rate'] = df['loan_int_rate'].fillna(df['loan_int_rate'].median())
    df['person_emp_length'] = df['person_emp_length'].fillna(df['person_emp_length'].median())
    
    return df