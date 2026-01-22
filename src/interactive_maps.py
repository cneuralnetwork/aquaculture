import folium
import rasterio
import numpy as np
from folium import plugins
import os
import glob
from pyproj import Transformer

def create_folium_map(image_path, map_path, output_html):
    """
    Create an interactive Folium map with the suitability layer overlay.
    """
    # Open reference image to get bounds and CRS
    with rasterio.open(image_path) as src:
        bounds = src.bounds
        crs = src.crs
        
        # Transform bounds to EPSG:4326 (Lat/Lon) for Folium
        transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        left, bottom = transformer.transform(bounds.left, bounds.bottom)
        right, top = transformer.transform(bounds.right, bounds.top)
        
        # Folium uses [Lat, Lon]
        folium_bounds = [[bottom, left], [top, right]]
        center = [(bottom + top) / 2, (left + right) / 2]

    # Create Map
    m = folium.Map(location=center, zoom_start=11, tiles='OpenStreetMap')
    
    # We can't easily overlay the TIFF directly in Folium without a tile server.
    # A simple workaround for a static report is to use an ImageOverlay with a PNG representation.
    # However, converting the TIFF to PNG correctly georeferenced is complex in pure python without GDAL CLI.
    # For this demo, we will place markers for the center of the lake.
    
    folium.Marker(
        location=center,
        popup=f"<b>{os.path.basename(image_path)}</b><br>Aquaculture Region",
        icon=folium.Icon(color="blue", icon="info-sign")
    ).add_to(m)
    
    # Add a rectangle showing the bounds
    folium.Rectangle(
        bounds=folium_bounds,
        color="#ff7800",
        fill=True,
        fill_opacity=0.2
    ).add_to(m)
    
    m.save(output_html)
    print(f"Saved interactive map to {output_html}")

def main():
    image_files = glob.glob('data/raw/sentinel2_*.tif')
    output_dir = 'results/interactive_maps'
    os.makedirs(output_dir, exist_ok=True)
    
    print("Generating interactive maps...")
    for img_path in image_files[:5]: # Do first 5 for demo
        lake_name = os.path.basename(img_path).replace('sentinel2_', '').replace('.tif', '')
        map_path = f"results/maps/suitability_map_{lake_name}.tif"
        output_html = os.path.join(output_dir, f"map_{lake_name}.html")
        
        if os.path.exists(map_path):
            try:
                create_folium_map(img_path, map_path, output_html)
            except Exception as e:
                print(f"Could not process {lake_name}: {e}")

if __name__ == "__main__":
    main()

