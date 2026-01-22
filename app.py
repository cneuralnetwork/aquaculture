import streamlit as st
import pandas as pd
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import joblib
import os
import glob
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Set Page Config
st.set_page_config(page_title="Aquaculture Suitability Dashboard", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load('models/random_forest_model.pkl')

@st.cache_data
def load_csv_data():
    return pd.read_csv('data/processed/aquaculture_dataset.csv')

def perform_clustering(df, n_clusters=4):
    """
    Perform K-Means clustering on the dataset features.
    """
    features = ['NDWI', 'MNDWI', 'NDVI', 'NDTI', 'Blue', 'Green', 'Red', 'NIR']
    X = df[features].dropna()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    
    X['Cluster'] = clusters
    return X, kmeans

def main():
    st.title("🐟 Aquaculture Suitability Evaluation System")
    st.markdown("""
    This dashboard evaluates water bodies for aquaculture suitability using **Sentinel-2 Satellite Imagery** and **Machine Learning**.
    """)
    
    # Sidebar
    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Go to:", ["Dashboard", "Unsupervised Analysis (Clustering)", "Methodology"])
    
    # Load Data
    model = load_model()
    
    # --- PAGE 1: DASHBOARD ---
    if page == "Dashboard":
        st.subheader("Satellite Image Analysis")
        
        # Select Lake
        image_files = glob.glob('data/raw/sentinel2_*.tif')
        lake_names = [os.path.basename(f).replace('sentinel2_', '').replace('.tif', '') for f in image_files]
        selected_lake = st.selectbox("Select a Region/Lake:", lake_names)
        
        if selected_lake:
            col1, col2 = st.columns(2)
            
            img_path = f"data/raw/sentinel2_{selected_lake}.tif"
            map_path = f"results/maps/suitability_map_{selected_lake}.tif"
            
            # 1. Display True Color Image
            with col1:
                st.write("### True Color Imagery (RGB)")
                if os.path.exists(img_path):
                    with rasterio.open(img_path) as src:
                        # Normalize bands for display
                        red = src.read(3)
                        green = src.read(2)
                        blue = src.read(1)
                        def normalize(band):
                            return (band - np.nanmin(band)) / (np.nanmax(band) - np.nanmin(band) + 1e-5)
                        rgb = np.dstack((normalize(red), normalize(green), normalize(blue)))
                        st.image(rgb, use_container_width=True)
                else:
                    st.error("Image not found.")

            # 2. Display Suitability Map
            with col2:
                st.write("### Suitability Map (ML Prediction)")
                if os.path.exists(map_path):
                    with rasterio.open(map_path) as src:
                        suitability = src.read(1)
                        
                        # Create custom colormap
                        cmap = mcolors.ListedColormap(['#ffcccc', '#00cc00'])
                        
                        # Plot using matplotlib to handle colormap
                        fig, ax = plt.subplots()
                        ax.imshow(suitability, cmap=cmap, interpolation='nearest')
                        ax.axis('off')
                        
                        # Legend
                        from matplotlib.patches import Patch
                        legend_elements = [Patch(facecolor='#ffcccc', label='Not Suitable'),
                                           Patch(facecolor='#00cc00', label='Suitable')]
                        ax.legend(handles=legend_elements, loc='upper right')
                        
                        st.pyplot(fig)
                        
                        # Stats
                        total_pixels = suitability.size
                        suitable_pixels = np.sum(suitability == 1)
                        percent_suitable = (suitable_pixels / total_pixels) * 100
                        st.metric("Suitable Area Percentage", f"{percent_suitable:.2f}%")
                else:
                    st.warning("Suitability map not generated yet. Run visualization script.")

    # --- PAGE 2: UNSUPERVISED ANALYSIS ---
    elif page == "Unsupervised Analysis (Clustering)":
        st.subheader("K-Means Clustering Analysis")
        st.write("Discovering natural groupings in water quality data without labels.")
        
        df = load_csv_data()
        
        n_clusters = st.slider("Number of Clusters:", 2, 6, 4)
        
        if st.button("Run Clustering"):
            with st.spinner("Running K-Means..."):
                clustered_df, kmeans = perform_clustering(df, n_clusters)
                
                # Scatter Plot
                st.write("### Cluster Visualization (NDWI vs NDVI)")
                fig, ax = plt.subplots(figsize=(10, 6))
                scatter = ax.scatter(clustered_df['NDWI'], clustered_df['NDVI'], c=clustered_df['Cluster'], cmap='viridis', alpha=0.5)
                ax.set_xlabel("NDWI (Water)")
                ax.set_ylabel("NDVI (Vegetation)")
                plt.colorbar(scatter, label='Cluster ID')
                st.pyplot(fig)
                
                # Cluster Statistics
                st.write("### Cluster Characteristics")
                stats = clustered_df.groupby('Cluster')[['NDWI', 'NDVI', 'NDTI']].mean()
                st.dataframe(stats)
                
                st.info("""
                **Interpretation:**
                - High NDVI clusters likely represent vegetation or algal blooms.
                - High NDTI clusters represent turbid water.
                - High NDWI + Low NDVI/NDTI represents clear water.
                """)

    # --- PAGE 3: METHODOLOGY ---
    elif page == "Methodology":
        st.subheader("How it works")
        st.markdown("""
        1. **Data Acquisition**: Sentinel-2 imagery via Google Earth Engine.
        2. **Preprocessing**: Cloud masking and atmospheric correction.
        3. **Indices Calculation**:
           - **NDWI**: Water content
           - **MNDWI**: Enhanced water delineation
           - **NDVI**: Vegetation / Algae
           - **NDTI**: Turbidity / Sediment
        4. **Machine Learning**: Random Forest Classifier trained on labeled samples.
        """)

if __name__ == "__main__":
    main()
