import pandas as pd
import joblib
import os
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from matplotlib import pyplot as plt
import seaborn as sns
import mlflow   
import mlflow.sklearn


mlflow.set_experiment("LeanTex_Model_Development")



def evaluate_model(test_path, model_path, path):

    if not os.path.exists(test_path) or not os.path.exists(model_path):
        print("Error: Missing data or model file.")
        return

    # 1. Load model and data
    model = joblib.load(model_path)
    df = pd.read_csv(test_path)
    X_test = df.drop(columns=['Final Status'])
    y_test = df['Final Status']


    '''# Load the scaler saved by training.py
    scaler = joblib.load('Models/scaler.pkl')
        
    # USE .transform(), NOT .fit_transform()!
    # You want to use the training rules, not create new ones.
    X_test = scaler.transform(X_test)'''


    # 2. Predict
    y_pred = model.predict(X_test)

    # 4. Feature Importance
    print("\n--- TOP PREDICTIVE FACTORS ---")
    if hasattr(model, 'feature_importances_'):
        importances = pd.Series(model.feature_importances_, index=X_test.columns)
        print(importances.sort_values(ascending=False))
    else:
        print("Model does not support feature importance attribute.")
    


    # 3. Results - Detailed Report
    print("\n--- TEST PERFORMANCE REPORT ---")
    # Classification report
    cr = classification_report(y_test, y_pred)
    print("Classification Report:")
    print(cr)
    # 2. Write it to a file
    # Save report using config filename
    report_path ='Models/testing_classification_report.txt' 
    with open(report_path, 'w') as f:
        f.write("--- TEST PERFORMANCE REPORT ---\n")
        f.write(cr)
    print("Classification report saved as text.")




    mlflow.set_experiment("LeanTex_Model_Development_decision_tree")
# 2. Get the active Run ID from the file created in training




    '''with mlflow.start_run():
        # Log metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)'''




    # Save it
    #with open(config["model_evaluation"]["classification_report_save_path"], "w") as f:
     #   f.write(cr)
    #print("Classification report saved!")

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)
    # Plot confusion matrix
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(path)
    print(f"Confusion matrix saved to {path}")
    plt.close()
    with open("requirements_2/run_id_2.txt", "r") as f:
        active_run_id = f.read().strip()

    # 3. Resume the run instead of starting a new one
        with mlflow.start_run(run_id=active_run_id):
        # 4. Log your validation/test metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')

            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            mlflow.log_metric("f1_score", f1)
            
            # Log your artifact (The path in dvc.yaml)
            
            mlflow.log_artifact("Models/testing_confusion_matrix.png")
            mlflow.log_artifact("Models/classification_report_testing.txt")

def main():
    # Ensure these paths are correct relative to your script location
    TEST_DATA = 'Data_spliting/test_data.csv'
    MODEL_FILE = 'Models/production_rf_model.pkl'
    path='Models/testing_confusion_matrix.png'
    print("--- Starting Testing Phase ---")
    evaluate_model(TEST_DATA, MODEL_FILE,path)

if __name__ == "__main__":
    main()