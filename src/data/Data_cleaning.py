# data_cleaning.py

import pandas as pd
import numpy as np

def clean_data(file_path):
    """
    Loads raw Excel data, performs type conversion, handles errors, 
    filters invalid rows, and calculates initial Status columns.
    """
    print("--- 1. DATA CLEANING & ACQUISITION ---")
    path= "data/production_time_dataset.csv"
    # 1.1 Load Data
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}. Please check the path.")
        return None

    # 1.2 Type Conversion and Coercion (Handling potential strings in number columns)
    df['targetTime'] = pd.to_numeric(df['targetTime'], errors='coerce')
    df['time'] = pd.to_numeric(df['time'], errors='coerce')
    df['userId'] = pd.to_numeric(df['userId'], errors='coerce')
    df['operationIds'] = pd.to_numeric(df['operationIds'], errors='coerce')
    df['productId'] = pd.to_numeric(df['productId'], errors='coerce')



    # 1.4 Calculate Time Variance and Raw Status
    df_clean['time variance'] = df_clean['targetTime'] - df_clean['time']
    # Status: 1 if time variance >= 0 (on target/ahead), else 0
    df_clean['Status'] = (df_clean['time variance'] >= 0).astype('Int64')    # NEW STEP: Remove specified columns
    # --------------------------------------------------------------------
    
    # 1.3 Data Cleaning and Filtering 
    df_clean = df[
        (df['targetTime'].notna()) & 
        (df['targetTime'] != 0) & 
        (df['targetTime'] < 1000) & 
        (df['time'].notna()) & 
        (df['time'] > 0)
    ].copy()

    columns_to_drop = [
        'reparationTime',
        'reparationCount', 
        'averageReparationTime', 
        'productionId', 
        'goodCount',
        'badCount',
        'updatedAt',
        'archivedAt',
        'archiveReason'
    ]
    
    df_clean = df_clean.drop(columns=columns_to_drop, errors='ignore')
    
    print(f"Cleaned data rows remaining: {len(df_clean)}")
    return df_clean

if __name__ == "__main__":
    path= "Data/production_time_dataset.csv"
    df = pd.read_csv(path)
    df_cleaned = clean_data(df)
    df_cleaned.to_csv("Data/production_time_dataset_cleaned.csv", index=False)
    print("Data cleaning complete. Saved to Data/production_time_dataset_cleaned.csv")