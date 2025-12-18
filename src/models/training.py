import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
import os
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler 

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)
    

def get_model(cfg):
    """Factory function to select and parameterize the model."""
    model_type = cfg['model_selection']['chosen_model']
    base_params = {'random_state': cfg['model_params']['random_state']}

    if model_type == "random_forest":
        # Merge base params with RF specific params
        params = {**base_params, **cfg['random_forest_params']}
        return RandomForestClassifier(**params)
    
    elif model_type == "logistic_regression":
        # LogisticRegression doesn't use random_state in all solvers, but good to have
        params = {**base_params, **cfg['logistic_regression_params']}
        return LogisticRegression(**params)
    
    elif model_type == "decision_tree":
        params = {**base_params, **cfg['decision_tree_params']}
        return DecisionTreeClassifier(**params)
    
    else:
        raise ValueError(f"Model type '{model_type}' is not supported.")

def train_model(train_path, model_name):
    cfy = load_config()


    if not os.path.exists(train_path):
        print(f"Error: {train_path} not found.")
        return

    # 1. Load data
    df = pd.read_csv(train_path)
    X_train = df.drop(columns=['Final Status'])
    y_train = df['Final Status']




    # 2. FEATURE SCALING (The Fix)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Save the scaler so you can use it in testing.py
    joblib.dump(scaler, 'Models/scaler.pkl')
    print("StandardScaler saved to Models/scaler.pkl")




    # 2. Initialize Model via Config
    model = get_model(cfy)
    print(f"Training {type(model).__name__} on {len(X_train)} samples...")


    # 3. Fit Model
    model.fit(X_train, y_train)

    # 4. Save Model
    joblib.dump(model, model_name)
    print(f"Model successfully saved as {model_name}")



def main():
    TRAIN_DATA = 'Data_spliting/train_data.csv'
    MODEL_OUTPUT = 'Models/production_rf_model.pkl'
    
    print("--- Starting Training Phase ---")
    train_model(TRAIN_DATA, MODEL_OUTPUT)
    print("--- Training Complete ---")

if __name__ == "__main__":
    main()





    

'''def train_model(train_path, model_name):
    cfy=load_config()
    if not os.path.exists(train_path):
        print(f"Error: {train_path} not found.")
        return

    # 1. Load data (already sorted by split_data.py)
    df = pd.read_csv(train_path)
    X_train = df.drop(columns=['Final Status'])
    y_train = df['Final Status']

    print(f"Training on {len(X_train)} samples...")

    # 2. Initialize Random Forest
    # class_weight='balanced' is important because 'Low Skills' (1) is a minority class
    model = RandomForestClassifier(
        n_estimators=cfy['model_params']['n_estimators'], 
        random_state=cfy['model_params']['random_state'], 
        class_weight='balanced',
        n_jobs=-1 # Uses all CPU cores for faster training
    )'''
