import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os
from matplotlib import pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
import os
import yaml





def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)
    

def validate_final_model(val_path, model_path):
    

    # 1. Load model and data
    model = joblib.load(model_path)
    df = pd.read_csv(val_path)
    X_val = df.drop(columns=['Final Status'])
    y_val = df['Final Status']

    '''
    # Load the scaler saved by training.py
    scaler = joblib.load('Models/scaler.pkl')
        
    # USE .transform(), NOT .fit_transform()!
    # You want to use the training rules, not create new ones.
    X_val = scaler.transform(X_val)'''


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



    mlflow.set_experiment("LeanTex_Model_Development_decision_tree")
    # 2. Get the active Run ID from the file created in training
    with open("requirements_2/run_id_2.txt", "r") as f:
        active_run_id = f.read().strip()

        # 3. Resume the run instead of starting a new one
        with mlflow.start_run(run_id=active_run_id):
        # 4. Log your validation/test metrics
            mlflow.log_metric("accuracy", acc)
        
            # Log your artifact (The path in dvc.yaml)
            mlflow.log_artifact("Models/validation_confusion_matrix.png")
            mlflow.log_artifact("Models/classification_report_validation.txt")




    '''with mlflow.start_run(run_name="Final_Validation_Run"):
        # Log metrics
        mlflow.log_metric("final_validation_accuracy", acc)
        
        # Log confusion matrix image
        mlflow.log_artifact('Models/validation_confusion_matrix.png')
        
        # Log classification report text file
        mlflow.log_artifact('Models/classification_report_validation.txt')'''




def main():
    VAL_DATA = 'Data_spliting/validation_data.csv'
    MODEL_FILE = 'production_rf_model.pkl'
    
    print("--- Starting Final Validation ---")
    validate_final_model(VAL_DATA, MODEL_FILE)
    print("--- Validation Process Finished ---")



if __name__ == "__main__":
    main()