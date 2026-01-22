import rasterio
import numpy as np
import pandas as pd
import os
import glob

def calculate_indices(blue, green, red, nir, swir):
    """
    Calculate spectral indices avoiding division by zero.
    B2=Blue, B3=Green, B4=Red, B8=NIR, B11=SWIR
    """
    np.seterr(divide='ignore', invalid='ignore')

    # NDWI = (Green - NIR) / (Green + NIR)
    ndwi = (green - nir) / (green + nir)
    
    # MNDWI = (Green - SWIR) / (Green + SWIR)
    mndwi = (green - swir) / (green + swir)
    
    # NDVI = (NIR - Red) / (NIR + Red)
    ndvi = (nir - red) / (nir + red)
    
    # NDTI = (Red - Green) / (Red + Green)
    ndti = (red - green) / (red + green)

    return ndwi, mndwi, ndvi, ndti

def label_pixel(mndwi, ndvi, ndti):
    """
    Label pixel suitability based on literature thresholds.
    0: Not Suitable
    1: Suitable
    """
    # 1. Water Mask: MNDWI > 0 (Standard threshold for water)
    is_water = mndwi > 0

    # 2. Suitability Criteria (Hypothetical thresholds based on general aquaculture requirements)
    # NDVI: Moderate values (-0.1 to 0.3) suggest some phytoplankton but not eutrophication/weeds.
    # NDTI: Lower values prefered, but not too clear. Let's assume -0.2 to 0.2 is acceptable range for this synthetic labeling.
    
    suitable_condition = (
        (ndvi > -0.1) & (ndvi < 0.3) & 
        (ndti > -0.1) & (ndti < 0.2)
    )
    
    # Label: 1 if water AND suitable, 0 otherwise (either land or unsuitable water)
    # However, for the dataset, we might want to filter only water pixels first?
    # Let's label:
    # 0: Non-water / Land
    # 1: Suitable Water
    # 2: Unsuitable Water (e.g. Algal bloom or High Turbidity)
    
    # For binary classification "Suitable vs Not Suitable for Aquaculture":
    # We really only care about Water bodies.
    
    labels = np.zeros_like(mndwi, dtype=int)
    
    # Mark Suitable
    labels[is_water & suitable_condition] = 1
    
    # Mark Unsuitable Water (Water but failed condition)
    labels[is_water & ~suitable_condition] = 0 
    
    # Mask out non-water (we can drop these later)
    # We'll use a mask for extraction
    return labels, is_water

def process_images(input_dir, output_csv):
    """
    Process all TIFF files, extract features, and save to CSV.
    """
    image_files = glob.glob(os.path.join(input_dir, "sentinel2_*.tif"))
    
    if not image_files:
        print("No image files found.")
        return

    data_list = []

    print(f"Found {len(image_files)} images.")

    for img_path in image_files:
        print(f"Processing {os.path.basename(img_path)}...")
        
        with rasterio.open(img_path) as src:
            # Read bands. Note: geemap export often puts bands in order.
            # We explicitly selected ['B2', 'B3', 'B4', 'B8', 'B11'] in acquisition.
            # Rasterio reads (band, height, width)
            
            # Check band count
            if src.count < 5:
                print(f"Skipping {img_path}: Not enough bands ({src.count})")
                continue

            blue = src.read(1).astype(float)
            green = src.read(2).astype(float)
            red = src.read(3).astype(float)
            nir = src.read(4).astype(float)
            swir = src.read(5).astype(float)

            # Calculate Indices
            ndwi, mndwi, ndvi, ndti = calculate_indices(blue, green, red, nir, swir)
            
            # Label Data
            labels, is_water = label_pixel(mndwi, ndvi, ndti)

            # Flatten and Filter
            # We only want to train on WATER pixels (suitable or not).
            # We discard land pixels to focus the model on distinguishing water quality.
            
            valid_mask = is_water & ~np.isnan(ndwi) & ~np.isnan(mndwi) & ~np.isnan(ndvi) & ~np.isnan(ndti)
            
            # Sampling: If image is too large, random sample?
            # For now, let's take all valid water pixels, or a subset if too huge.
            # To prevent memory explosion, let's take a 10% sample of valid water pixels per image.
            
            flat_indices = np.flatnonzero(valid_mask)
            if len(flat_indices) == 0:
                print(f"No water pixels found in {img_path}")
                continue
                
            # Random sample 5000 pixels per lake to balance the dataset roughly
            sample_size = min(len(flat_indices), 5000)
            sampled_indices = np.random.choice(flat_indices, sample_size, replace=False)
            
            # Extract values
            rows, cols = np.unravel_index(sampled_indices, blue.shape)
            
            df_dict = {
                'Blue': blue[rows, cols],
                'Green': green[rows, cols],
                'Red': red[rows, cols],
                'NIR': nir[rows, cols],
                'SWIR': swir[rows, cols],
                'NDWI': ndwi[rows, cols],
                'MNDWI': mndwi[rows, cols],
                'NDVI': ndvi[rows, cols],
                'NDTI': ndti[rows, cols],
                'Label': labels[rows, cols],
                'Region': os.path.basename(img_path).replace('sentinel2_', '').replace('.tif', '')
            }
            
            data_list.append(pd.DataFrame(df_dict))

    if data_list:
        final_df = pd.concat(data_list, ignore_index=True)
        # Drop rows with infinity or NaN just in case
        final_df.replace([np.inf, -np.inf], np.nan, inplace=True)
        final_df.dropna(inplace=True)
        
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        final_df.to_csv(output_csv, index=False)
        print(f"Dataset saved to {output_csv}")
        print(f"Total samples: {len(final_df)}")
        print(f"Class distribution:\n{final_df['Label'].value_counts()}")
    else:
        print("No data extracted.")

if __name__ == "__main__":
    process_images('data/raw', 'data/processed/aquaculture_dataset.csv')

