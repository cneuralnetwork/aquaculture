# Remote Sensing and Machine Learning for Aquaculture Suitability Evaluation

## 📌 Executive Summary

This project presents an automated, data-driven framework for identifying optimal aquaculture zones using satellite remote sensing and machine learning. By leveraging **Sentinel-2** imagery and **Google Earth Engine (GEE)**, the system extracts critical water quality parameters (spectral indices) to classify water bodies as "Suitable" or "Not Suitable" for aquaculture.

The solution integrates a scalable pipeline for data acquisition, feature engineering, predictive modeling (**Random Forest** & **XGBoost**), and interactive visualization via a **Streamlit** dashboard.

---

## 📂 Project Architecture

The repository is organized into modular components for scalability and maintainability:

```
.
├── data/
│   ├── raw/                 # Raw Sentinel-2 GeoTIFF imagery (not tracked by git)
│   └── processed/           # Extracted tabular datasets (CSV)
├── models/                  # Serialized ML models (.pkl)
├── results/
│   ├── maps/                # Generated suitability maps (GeoTIFF) & visual plots
│   ├── plots/               # Statistical analysis charts (ROC, Correlation, etc.)
│   └── interactive_maps/    # Folium HTML interactive maps
├── src/
│   ├── data_acquisition.py  # GEE interface for automated image retrieval
│   ├── feature_extraction.py# Spectral index calculation & dataset generation
│   ├── model_training.py    # ML training, evaluation, and serialization
│   ├── visualization.py     # Static map generation & overlay visualization
│   ├── analysis_plots.py    # Comprehensive statistical plotting script
│   └── interactive_maps.py  # Generation of interactive HTML maps
├── app.py                   # Interactive Streamlit Web Dashboard
├── requirements.txt         # Project dependencies
├── RESULTS.md               # Detailed performance metrics and analysis
└── README.md                # Project documentation
```

---

## ⚙️ Prerequisites & Installation

### System Requirements
- **Python**: Version 3.10 or higher.
- **Google Earth Engine Account**: Access enabled for the associated Google Cloud Project.
- **Storage**: Sufficient disk space for satellite imagery (~50-100MB per region).

### Setup Instructions

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/your-username/aquaculture-evaluation.git
    cd aquaculture-evaluation
    ```

2.  **Initialize Virtual Environment**
    ```bash
    python3 -m venv venv
    source venv/bin/activate  # Windows: venv\Scripts\activate
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Google Earth Engine Authentication**
    Authenticate the GEE command-line tool and link your Google Cloud Project.
    ```bash
    earthengine authenticate
    earthengine set_project <YOUR_PROJECT_ID>
    ```

---

## 🚀 Usage Pipeline

The project follows a linear execution workflow. Run the following scripts in order:

### 1. Data Acquisition
Fetches multi-spectral Sentinel-2 imagery for 20+ defined Regions of Interest (ROIs).
```bash
python src/data_acquisition.py
```

### 2. Feature Engineering
Calculates spectral indices (**NDWI**, **MNDWI**, **NDVI**, **NDTI**) and constructs the labeled dataset.
```bash
python src/feature_extraction.py
```

### 3. Model Training
Trains Random Forest and XGBoost classifiers, performs evaluation, and saves the optimal model.
```bash
python src/model_training.py
```
*Key Metric: Random Forest F1-Score > 0.99*

### 4. Visualization & Analysis
Generates suitability maps (GeoTIFF) and comprehensive statistical plots.
```bash
python src/visualization.py
python src/analysis_plots.py
```

### 5. Interactive Dashboard
Launch the web interface for real-time exploration and unsupervised clustering analysis.
```bash
streamlit run app.py
```

---

## 🔬 Methodology

### Data Sources
- **Sentinel-2 MSI**: Level-2A Bottom-of-Atmosphere reflectance.
- **Bands Used**: Blue (B2), Green (B3), Red (B4), NIR (B8), SWIR (B11).

### Spectral Indices
The model relies on physically meaningful indices derived from spectral bands:
1.  **NDWI (Normalized Difference Water Index)**: Delineates open water features.
2.  **MNDWI (Modified NDWI)**: Enhanced water extraction, suppressing built-up noise.
3.  **NDVI (Normalized Difference Vegetation Index)**: Detects floating vegetation and algal blooms.
4.  **NDTI (Normalized Difference Turbidity Index)**: Proxy for water clarity and suspended sediment.

### Machine Learning Approach
- **Supervised Learning**: Random Forest Classifier (n_estimators=100) trained on synthetic labels derived from literature-standard thresholds.
- **Unsupervised Learning**: K-Means clustering (integrated in Dashboard) for exploratory data analysis and pattern discovery.

---

## 📊 Results Summary

For a detailed breakdown of metrics, confusion matrices, and feature importance, please refer to **[RESULTS.md](RESULTS.md)**.

- **Best Model**: Random Forest
- **Accuracy**: 99.99% (Test Set)
- **Key Determinants**: NDVI (Vegetation) and NDTI (Turbidity) were identified as the most influential features for suitability classification.

---

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**Developed for Project Apeksha** | *2026*
