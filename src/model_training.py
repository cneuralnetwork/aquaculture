import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib
import os

def load_data(filepath):
    """
    Load dataset from CSV.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"Dataset loaded. Shape: {df.shape}")
    return df

def train_models(X_train, y_train):
    """
    Train Random Forest and XGBoost models.
    """
    print("\nTraining Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf_model.fit(X_train, y_train)
    
    print("Training XGBoost...")
    # XGBoost usually handles imbalance via scale_pos_weight
    # Calculate ratio of negative to positive samples
    neg_count = np.sum(y_train == 0)
    pos_count = np.sum(y_train == 1)
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1
    
    xgb_model = XGBClassifier(
        use_label_encoder=False, 
        eval_metric='logloss', 
        random_state=42,
        scale_pos_weight=scale_pos_weight
    )
    xgb_model.fit(X_train, y_train)
    
    return rf_model, xgb_model

def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluate model performance.
    """
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\n--- {model_name} Evaluation ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred)
    return cm, acc, f1

def plot_feature_importance(model, feature_names, model_name="Model", output_dir="results"):
    """
    Plot and save feature importance.
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(10, 6))
        plt.title(f"Feature Importances ({model_name})")
        plt.bar(range(len(importances)), importances[indices], align="center")
        plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
        plt.tight_layout()
        
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(os.path.join(output_dir, f"feature_importance_{model_name.replace(' ', '_')}.png"))
        print(f"Feature importance plot saved for {model_name}.")
        # plt.show() # Commented out for non-interactive run

def main():
    data_path = 'data/processed/aquaculture_dataset.csv'
    model_dir = 'models'
    results_dir = 'results'
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # 1. Load Data
    try:
        df = load_data(data_path)
    except FileNotFoundError as e:
        print(e)
        return

    # 2. Preprocessing
    # Drop non-feature columns
    features = ['Blue', 'Green', 'Red', 'NIR', 'SWIR', 'NDWI', 'MNDWI', 'NDVI', 'NDTI']
    target = 'Label'
    
    X = df[features]
    y = df[target]

    # 3. Data Splitting
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples: {X_test.shape[0]}")

    # 4. Model Training
    rf_model, xgb_model = train_models(X_train, y_train)

    # 5. Evaluation
    rf_cm, rf_acc, rf_f1 = evaluate_model(rf_model, X_test, y_test, "Random Forest")
    xgb_cm, xgb_acc, xgb_f1 = evaluate_model(xgb_model, X_test, y_test, "XGBoost")

    # 6. Feature Importance
    plot_feature_importance(rf_model, features, "Random Forest", results_dir)
    plot_feature_importance(xgb_model, features, "XGBoost", results_dir)

    # 7. Save Models
    joblib.dump(rf_model, os.path.join(model_dir, 'random_forest_model.pkl'))
    joblib.dump(xgb_model, os.path.join(model_dir, 'xgboost_model.pkl'))
    print(f"\nModels saved to {model_dir}")

    # Recommendation
    best_model = "Random Forest" if rf_f1 > xgb_f1 else "XGBoost"
    print(f"\nRecommended Model based on F1-Score: {best_model}")

if __name__ == "__main__":
    main()

