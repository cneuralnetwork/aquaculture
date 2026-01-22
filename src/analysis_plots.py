import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
import joblib
import os

def load_data(filepath):
    return pd.read_csv(filepath)

def plot_correlation_matrix(df, output_path):
    """
    Plot correlation heatmap of features.
    """
    plt.figure(figsize=(10, 8))
    features = ['Blue', 'Green', 'Red', 'NIR', 'SWIR', 'NDWI', 'MNDWI', 'NDVI', 'NDTI']
    corr = df[features].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved Correlation Matrix to {output_path}")

def plot_scatter_indices(df, output_path):
    """
    Scatter plot of NDWI vs NDVI colored by Suitability.
    """
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df.sample(5000, random_state=42), x='NDWI', y='NDVI', hue='Label', palette={0: 'red', 1: 'green'}, alpha=0.6)
    plt.title("NDWI vs NDVI (Sampled 5000 points)")
    plt.xlabel("NDWI (Water Content)")
    plt.ylabel("NDVI (Vegetation Content)")
    
    # Add a custom legend
    plt.legend(title='Suitability', labels=['Not Suitable', 'Suitable'])
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved Indices Scatter Plot to {output_path}")

def plot_spectral_signature(df, output_path):
    """
    Plot the average spectral signature for Suitable vs Not Suitable classes.
    """
    bands = ['Blue', 'Green', 'Red', 'NIR', 'SWIR']
    
    # Calculate means
    means = df.groupby('Label')[bands].mean()
    stds = df.groupby('Label')[bands].std()
    
    plt.figure(figsize=(10, 6))
    
    x = np.arange(len(bands))
    
    # Plot Not Suitable
    plt.errorbar(x, means.loc[0], yerr=stds.loc[0], fmt='-o', color='red', label='Not Suitable', capsize=5)
    
    # Plot Suitable
    plt.errorbar(x, means.loc[1], yerr=stds.loc[1], fmt='-o', color='green', label='Suitable', capsize=5)
    
    plt.xticks(x, bands)
    plt.title("Average Spectral Signature (Reflectance)")
    plt.ylabel("Surface Reflectance")
    plt.xlabel("Spectral Bands")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved Spectral Signature Plot to {output_path}")

def plot_confusion_matrix_heatmap(model, X, y, output_path):
    """
    Plot Confusion Matrix as a heatmap.
    """
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f"Confusion Matrix ({type(model).__name__})")
    plt.xticks([0.5, 1.5], ['Not Suitable', 'Suitable'])
    plt.yticks([0.5, 1.5], ['Not Suitable', 'Suitable'])
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved Confusion Matrix to {output_path}")

def plot_roc_curve(model, X, y, output_path):
    """
    Plot ROC Curve.
    """
    # Get probabilities for the positive class
    if hasattr(model, "predict_proba"):
        y_probs = model.predict_proba(X)[:, 1]
    else:
        print("Model does not support probability prediction.")
        return

    fpr, tpr, _ = roc_curve(y, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve ({type(model).__name__})')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved ROC Curve to {output_path}")

def main():
    data_path = 'data/processed/aquaculture_dataset.csv'
    model_path = 'models/random_forest_model.pkl'
    output_dir = 'results/plots'
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load Data
    df = load_data(data_path)
    features = ['Blue', 'Green', 'Red', 'NIR', 'SWIR', 'NDWI', 'MNDWI', 'NDVI', 'NDTI']
    X = df[features]
    y = df['Label']
    
    # Load Model
    model = joblib.load(model_path)
    
    # 1. Feature Correlation Matrix
    plot_correlation_matrix(df, os.path.join(output_dir, 'correlation_matrix.png'))
    
    # 2. Scatter Plot (NDWI vs NDVI)
    plot_scatter_indices(df, os.path.join(output_dir, 'scatter_ndwi_ndvi.png'))
    
    # 3. Spectral Signature
    plot_spectral_signature(df, os.path.join(output_dir, 'spectral_signature.png'))
    
    # 4. Confusion Matrix Heatmap
    plot_confusion_matrix_heatmap(model, X, y, os.path.join(output_dir, 'confusion_matrix_heatmap.png'))
    
    # 5. ROC Curve
    plot_roc_curve(model, X, y, os.path.join(output_dir, 'roc_curve.png'))

if __name__ == "__main__":
    main()

