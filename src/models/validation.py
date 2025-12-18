import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os
from matplotlib import pyplot as plt
import seaborn as sns

def validate_final_model(val_path, model_path):
    

    # 1. Load model and data
    model = joblib.load(model_path)
    df = pd.read_csv(val_path)
    X_val = df.drop(columns=['Final Status'])
    y_val = df['Final Status']


    # Load the scaler saved by training.py
    scaler = joblib.load('Models/scaler.pkl')
        
    # USE .transform(), NOT .fit_transform()!
    # You want to use the training rules, not create new ones.
    X_val = scaler.transform(X_val)




    # 2. Final Prediction
    y_pred = model.predict(X_val)

    # 3. Final Accuracy
    acc = accuracy_score(y_val, y_pred)
    print(f"\nFINAL VALIDATION RESULTS")
    print(f"Targeting: Latest production batches")
    print(f"Final Accuracy: {acc:.4f}")


    # 1. Generate the matrix data
    cm = confusion_matrix(y_val, y_pred)
    print("\n--- Raw Confusion Matrix ---")
    print(cm)

    # 2. Save it as a visual image (Better for your internship report!)
    from sklearn.metrics import ConfusionMatrixDisplay

    disp = ConfusionMatrixDisplay.from_predictions(y_val, y_pred, cmap='Blues')
    plt.title("Validation Confusion Matrix")
    plt.savefig('Models/validation_confusion_matrix.png')


    # 3. Results - Detailed Report
    print("\n--- TEST PERFORMANCE REPORT ---")
    # Classification report
    cr = classification_report(y_val, y_pred)
    print("Classification Report validation:")
    print(cr)
    # 2. Write it to a file
    with open('Models/classification_report_validation.txt', 'w') as f:
        f.write("--- TEST PERFORMANCE REPORT ---\n")
        f.write(cr)
    print("Classification report saved as text.")





def main():
    VAL_DATA = 'Data_spliting/validation_data.csv'
    MODEL_FILE = 'production_rf_model.pkl'
    
    print("--- Starting Final Validation ---")
    validate_final_model(VAL_DATA, MODEL_FILE)
    print("--- Validation Process Finished ---")

if __name__ == "__main__":
    main()