import rasterio
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import joblib
import os
import glob
from feature_extraction import calculate_indices

def generate_suitability_map(model_path, input_image_path, output_map_path):
    """
    Apply the trained model to an entire satellite image to generate a suitability map.
    """
    print(f"Generating map for {os.path.basename(input_image_path)}...")
    
    # Load Model
    model = joblib.load(model_path)
    
    with rasterio.open(input_image_path) as src:
        # Read bands
        if src.count < 5:
            print(f"Skipping {input_image_path}: Not enough bands")
            return

        blue = src.read(1).astype(float)
        green = src.read(2).astype(float)
        red = src.read(3).astype(float)
        nir = src.read(4).astype(float)
        swir = src.read(5).astype(float)
        
        # Calculate Indices
        ndwi, mndwi, ndvi, ndti = calculate_indices(blue, green, red, nir, swir)
        
        # Prepare Features for Prediction
        # Flatten arrays
        original_shape = blue.shape
        
        # Create a DataFrame-like structure (numpy array)
        features = np.stack([
            blue.flatten(), green.flatten(), red.flatten(), 
            nir.flatten(), swir.flatten(), 
            ndwi.flatten(), mndwi.flatten(), ndvi.flatten(), ndti.flatten()
        ], axis=1)
        
        # Handle NaNs (Mask them out for prediction, put them back later)
        # We need a mask of valid pixels
        valid_mask = ~np.isnan(features).any(axis=1)
        
        # Initialize result array with 0 (Not Suitable) or a nodata value
        suitability_flat = np.zeros(original_shape[0] * original_shape[1])
        
        if np.sum(valid_mask) > 0:
            # Predict only on valid pixels
            predictions = model.predict(features[valid_mask])
            suitability_flat[valid_mask] = predictions
            
        # Reshape back to image
        suitability_map = suitability_flat.reshape(original_shape)
        
        # Save as GeoTIFF
        profile = src.profile
        profile.update(count=1, dtype=rasterio.uint8)
        
        with rasterio.open(output_map_path, 'w', **profile) as dst:
            dst.write(suitability_map.astype(rasterio.uint8), 1)
            
        return suitability_map

def visualize_results(suitability_map, input_image_path, output_plot_path):
    """
    Create a side-by-side plot of RGB image and Suitability Map.
    """
    with rasterio.open(input_image_path) as src:
        # Create RGB Composite (Red, Green, Blue) -> Bands 3, 2, 1
        # Normalize for display
        red = src.read(3)
        green = src.read(2)
        blue = src.read(1)
        
        def normalize(band):
            band_min, band_max = np.nanmin(band), np.nanmax(band)
            return (band - band_min) / ((band_max - band_min) + 1e-5)

        rgb = np.dstack((normalize(red), normalize(green), normalize(blue)))
    
    # Plot
    fig, ax = plt.subplots(1, 2, figsize=(15, 7))
    
    ax[0].imshow(rgb)
    ax[0].set_title(f"True Color (RGB) - {os.path.basename(input_image_path)}")
    ax[0].axis('off')
    
    # Custom Colormap for Suitability
    # 0: Not Suitable (Gray/Red), 1: Suitable (Blue/Green)
    cmap = mcolors.ListedColormap(['#ffcccc', '#00cc00']) # Light Red, Green
    
    # Mask out 0s if they are background? Or keep them.
    # Let's plot the map directly.
    im = ax[1].imshow(suitability_map, cmap=cmap, interpolation='nearest')
    ax[1].set_title("Aquaculture Suitability Map")
    ax[1].axis('off')
    
    # Legend
    # Create a proxy artist for the legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#ffcccc', label='Not Suitable'),
                       Patch(facecolor='#00cc00', label='Suitable')]
    ax[1].legend(handles=legend_elements, loc='upper right')

    plt.tight_layout()
    plt.savefig(output_plot_path)
    plt.close()
    print(f"Visualization saved to {output_plot_path}")

def main():
    raw_data_dir = 'data/raw'
    output_dir = 'results/maps'
    model_path = 'models/random_forest_model.pkl'
    
    os.makedirs(output_dir, exist_ok=True)
    
    image_files = glob.glob(os.path.join(raw_data_dir, "sentinel2_*.tif"))
    
    # Limit to first 5 for demonstration to save time, or process all?
    # Process ALL lakes found in the data/raw directory
    key_lakes = [] # Empty list not used anymore
    
    processed_count = 0
    for img_path in image_files:
        lake_name = os.path.basename(img_path).replace('sentinel2_', '').replace('.tif', '')
        
        # Process ALL lakes
        output_map_path = os.path.join(output_dir, f"suitability_map_{lake_name}.tif")
        output_plot_path = os.path.join(output_dir, f"viz_{lake_name}.png")
        
        # Skip if already exists to save time? Or overwrite? Let's overwrite to be safe or check existence.
        # if os.path.exists(output_map_path):
        #     print(f"Skipping {lake_name}, map already exists.")
        #     continue

        suitability = generate_suitability_map(model_path, img_path, output_map_path)
        if suitability is not None:
            visualize_results(suitability, img_path, output_plot_path)
            processed_count += 1
    
    print(f"\nProcessed {processed_count} visualization maps.")

if __name__ == "__main__":
    main()

