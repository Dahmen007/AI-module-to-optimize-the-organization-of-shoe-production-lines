import pandas as pd
import joblib
import os
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from matplotlib import pyplot as plt
import seaborn as sns



def evaluate_model(test_path, model_path, path):

    if not os.path.exists(test_path) or not os.path.exists(model_path):
        print("Error: Missing data or model file.")
        return

    # 1. Load model and data
    model = joblib.load(model_path)
    df = pd.read_csv(test_path)
    X_test = df.drop(columns=['Final Status'])
    y_test = df['Final Status']



    # Load the scaler saved by training.py
    scaler = joblib.load('Models/scaler.pkl')
        
    # USE .transform(), NOT .fit_transform()!
    # You want to use the training rules, not create new ones.
    X_test = scaler.transform(X_test)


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

def main():
    # Ensure these paths are correct relative to your script location
    TEST_DATA = 'Data_spliting/test_data.csv'
    MODEL_FILE = 'Models/production_rf_model.pkl'
    path='Models/testing_confusion_matrix.png'
    print("--- Starting Testing Phase ---")
    evaluate_model(TEST_DATA, MODEL_FILE,path)

if __name__ == "__main__":
    main()