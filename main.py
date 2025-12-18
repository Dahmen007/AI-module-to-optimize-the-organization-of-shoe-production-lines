import os
import pandas as pd
from src.common.data.Data_cleaning import clean_data
from src.common.data.Data_preprocessing import preprocess_data
from src.common.data.Data_processing import process_and_aggregate_data

# Define the root directory of the project
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Define file paths relative to the project structure
# Assumes 'Data' folder is parallel to 'src' and 'main.py'
DATA_FILE_PATH = os.path.join(PROJECT_ROOT, 'Data', 'production_time_dataset.csv')


def main():
    """
    Orchestrates the entire data pipeline: cleaning, preprocessing, and aggregation.
    """
    print("--- Starting Production Time Data Analysis Pipeline ---")
    print(f"Loading data from: {DATA_FILE_PATH}")
    print("-" * 50)

    # 1. Clean Data
    df_cleaned = clean_data(DATA_FILE_PATH)

    if df_cleaned is None or df_cleaned.empty:
        print("Pipeline aborted due to data loading or cleaning issues.")
        return

    # 2. Preprocess Data (Indexing and Batching)
    df_preprocessed = preprocess_data(df_cleaned)

    # 3. Process and Aggregate Data
    final_result = process_and_aggregate_data(df_preprocessed)

    # 4. Final Output and Reporting
    print("-" * 50)
    print("ANALYSIS COMPLETE.")
    print(f"Total Aggregated Records: {len(final_result)}")
    print("\n--- FINAL AGGREGATED RESULT (Head) ---")
    
    # Print the first 10 rows of the final aggregated table using markdown format
    print(final_result.head(10).to_markdown(index=False))

    # Optional: Save the final result to the Data folder
    # output_path = os.path.join(PROJECT_ROOT, 'Data', 'processed_summary.csv')
    # final_result.to_csv(output_path, index=False)
    # print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()