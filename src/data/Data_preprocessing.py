# data_preprocessing.py

import pandas as pd
import numpy as np

def add_index(group):
    """Helper function: Adds a local sequential index that resets for each operationIds/userId group."""
    group['Index'] = np.arange(len(group))
    return group

def preprocess_data(df_clean):
    """
    Sorts the data and adds the sequential Index and Batch ID features.
    """
    print("--- 2. DATA PREPROCESSING & FEATURE ENGINEERING ---")

    # 2.1 Sort (Crucial for sequential indexing/batching)
    df_sorted = df_clean.sort_values(by=['operationIds', 'userId', 'date']).reset_index(drop=True)

    # 2.2 Grouping and Adding Local Sequential Index
    # This step replaces the M code: Table.Group + Table.AddIndexColumn
    df_indexed = df_sorted.groupby(['operationIds', 'userId']).cumcount()

    # 2.3 Create the "Batch" ID feature 
    # M code equivalent: Number.IntegerDivide([Index], 4)
    df_indexed['Batch'] = df_indexed['Index'] // 4 

    return df_indexed

if __name__ == "__main__":
    
    print("\n--- Running Data Preprocessing Module Directly ---")
    path= "data/production_time_dataset_cleaned.csv"

    try:
        # 1. Load the file from the cleaning stage
        print(f"Loading data from:")
        df_cleaned = pd.read_csv(path)

        # 2. Execute the main function of this module
        df_preprocessed = preprocess_data(df_cleaned)

        # 3. Save the result to a new file
        df_preprocessed.to_csv("Data/production_time_dataset_preprocessed.csv", index=False)
        
        # 4. Output the result confirmation
        print(f"\n✅ Execution successful. {len(df_preprocessed)} rows processed.")
        print(f"Intermediate result saved to:")
        print("\n--- Preprocessed Data Head (Index and Batch Check) ---")
        print(df_preprocessed[['operationIds', 'userId', 'date', 'Index', 'Batch']].head(10).to_markdown(index=False))

    except FileNotFoundError:
        print(f"\n❌ ERROR: Input file not found.")
        print(f"Please ensure  exists in the 'Data' folder.")
        
    except Exception as e:
        print(f"\n❌ An error occurred during execution: {e}")