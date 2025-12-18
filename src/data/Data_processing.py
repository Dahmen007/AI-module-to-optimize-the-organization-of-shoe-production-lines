import pandas as pd
import numpy as np

def calculate_final_status(avg_val):
    """
    Condition logic for the Final Status:
    - 1.0 (Perfect) -> 2
    - > 0.5 (Majority) -> 1
    - <= 0.5 (Failure) -> 0
    """
    if avg_val == 1:
        return 2
    elif avg_val > 0.5:
        return 1
    else:
        return 0

def process_final_results(df_preprocessed):
    print("--- 3 & 4. AGGREGATION & FINAL STATUS CALCULATION ---")

    # --- Step 3: First Aggregation (Detailed Batch Summary) ---
    # Grouping by Operation, User, and Batch
    detailed_grouped = df_preprocessed.groupby(['operationIds', 'userId', 'Batch']).agg(
        Rows_Count=('Status', 'count'),
        Average_Status=('Status', 'mean'),
        Average_Time_Variance=('time variance', 'mean')
    ).reset_index()

    # Determine Summary Status (1 if mean > 0.5, else 0)
    detailed_grouped['Summary Status'] = (detailed_grouped['Average_Status'] > 0.5).astype(int)

    # --- Step 4: Final Status Calculation (Operation + Batch Level) ---
    # Calculate the average of 'Summary Status' per Operation and Batch
    op_batch_avg = detailed_grouped.groupby(['operationIds', 'Batch'])['Summary Status'].mean().reset_index()
    
    # Apply the 0, 1, 2 logic to get 'Final Status'
    op_batch_avg['Final Status'] = op_batch_avg['Summary Status'].apply(calculate_final_status)
    
    # Drop the temporary mean column before merging
    op_batch_avg = op_batch_avg.drop(columns=['Summary Status'])

    # --- Step 5: Merge Final Status Back to Detailed Summary ---
    # Equivalent to M code: Table.NestedJoin + Table.ExpandTableColumn
    final_results = pd.merge(
        detailed_grouped, 
        op_batch_avg, 
        on=['operationIds', 'Batch'], 
        how='left'
    )

    # --- Step 6: Final Sort ---
    final_results = final_results.sort_values(by=['operationIds', 'Batch', 'userId']).reset_index(drop=True)

    return final_results

if __name__ == "__main__":
    input_path = "Data/production_time_dataset_preprocessed.csv"
    output_path = "Data/production_time_final_results.csv"

    try:
        # 1. Load data from preprocessing stage
        df_input = pd.read_csv(input_path)

        # 2. Process final results
        df_final = process_final_results(df_input)

        # 3. Save to CSV
        df_final.to_csv(output_path, index=False)

        print(f"\n✅ Final processing successful. Results saved to: {output_path}")
        print("\n--- Final Results Preview ---")
        print(df_final.head(10).to_markdown(index=False))

    except Exception as e:
        print(f"\n❌ Error: {e}")