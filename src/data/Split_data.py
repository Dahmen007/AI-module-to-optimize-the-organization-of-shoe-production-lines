import pandas as pd
import os
import yaml



def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)
    



def split_production_data(input_file):
    cfy = load_config()

    """
    Sorts the data and splits it sequentially (No Shuffling) 
    to preserve the order of operations and batches.
    """
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return

    # 1. Load data
    df = pd.read_csv(input_file)
    
    # 2. Sort the dataset
    # We sort by operationIds and Batch to maintain the logical production sequence
    df = df.sort_values(by=['operationIds', 'Batch','userId']).reset_index(drop=True)
    print(f"Dataset sorted by Operation and Batch. Total rows: {len(df)}")

    # 3. Define split points (80% Train, 10% Test, 10% Val)

    train_size = cfy['split_data']['train_end']
    test_size = cfy['split_data']['test_end']

    n = len(df)
    train_end = int(n * train_size)
    test_end = int(n * (train_size + test_size))
    val_end = n  # Remaining for validation

    # 4. Sequential Split (No Shuffling)
    # This ensures we train on early batches/operations and test on later ones
    train_df = df.iloc[:train_end]
    test_df = df.iloc[train_end:test_end]
    val_df = df.iloc[test_end:]

    # 5. Save to CSVs
    train_df.to_csv('Data_spliting/train_data.csv', index=False)
    test_df.to_csv('Data_spliting/test_data.csv', index=False)
    val_df.to_csv('Data_spliting/validation_data.csv', index=False)

    print("\nSequential Data splitting complete:")
    print(f"- Train set: {train_df.shape[0]} rows (Oldest data)")
    print(f"- Test set: {test_df.shape[0]} rows (Intermediate data)")
    print(f"- Validation set: {val_df.shape[0]} rows (Newest/Latest data)")

def main():
    FILENAME = 'Data/production_time_final_results.csv'
    print("Starting sequential data preparation...")
    split_production_data(FILENAME)
    print("Process finished successfully.")

if __name__ == "__main__":
    main()