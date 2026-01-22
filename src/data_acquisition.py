import ee
import geemap
import os

def initialize_gee():
    """Initialize Google Earth Engine."""
    try:
        # Try initializing with the specific project
        ee.Initialize(project='hale-skill-485120-f7')
        print("Google Earth Engine initialized successfully.")
    except Exception as e:
        print(f"GEE Initialization failed: {e}")
        print("Trying to authenticate...")
        try:
            ee.Authenticate()
            ee.Initialize(project='hale-skill-485120-f7')
        except Exception as e2:
            print(f"Authentication failed: {e2}")
            raise e2

def get_sentinel2_data(roi, start_date, end_date, cloud_percentage=20):
    """
    Fetch Sentinel-2 data, mask clouds, and return a median composite.
    """
    # Load Sentinel-2 Surface Reflectance
    s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')

    # Cloud masking function for Sentinel-2
    def mask_s2_clouds(image):
        qa = image.select('QA60')
        # Bits 10 and 11 are clouds and cirrus, respectively.
        cloud_bit_mask = 1 << 10
        cirrus_bit_mask = 1 << 11
        mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(
               qa.bitwiseAnd(cirrus_bit_mask).eq(0))
        return image.updateMask(mask).divide(10000)

    # Filter collection
    filtered_col = s2.filterBounds(roi) \
                     .filterDate(start_date, end_date) \
                     .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', cloud_percentage)) \
                     .map(mask_s2_clouds) \
                     .select(['B2', 'B3', 'B4', 'B8', 'B11']) # Blue, Green, Red, NIR, SWIR

    print(f"Number of images found: {filtered_col.size().getInfo()}")

    # Create a median composite
    composite = filtered_col.median().clip(roi)
    return composite

def main():
    initialize_gee()

    # 1. Define ROIs: Multiple lakes/aquaculture regions in India
    # Format: "Name": ee.Geometry.Polygon([...]) or ee.Geometry.Point([lon, lat]).buffer(size)
    # Using Points with buffer for simplicity to ensure we capture the water body center/area
    
    rois = {
        "Chilika_Lake": ee.Geometry.Point([85.4166, 19.7166]).buffer(10000).bounds(),
        "Kolleru_Lake": ee.Geometry.Point([81.2000, 16.6166]).buffer(10000).bounds(),
        "Pulicat_Lake": ee.Geometry.Point([80.3166, 13.5666]).buffer(10000).bounds(),
        "Vembanad_Lake": ee.Geometry.Point([76.3833, 9.5833]).buffer(10000).bounds(),
        "Wular_Lake": ee.Geometry.Point([74.5500, 34.3333]).buffer(5000).bounds(),
        "Loktak_Lake": ee.Geometry.Point([93.7833, 24.5500]).buffer(5000).bounds(),
        "Sambhar_Salt_Lake": ee.Geometry.Point([75.0833, 26.9166]).buffer(10000).bounds(),
        "Dal_Lake": ee.Geometry.Point([74.8666, 34.1166]).buffer(3000).bounds(),
        "Pangong_Tso": ee.Geometry.Point([78.6666, 33.7166]).buffer(10000).bounds(),
        "Bhimtal_Lake": ee.Geometry.Point([79.5666, 29.3500]).buffer(2000).bounds(),
        "Nainital_Lake": ee.Geometry.Point([79.4666, 29.3833]).buffer(2000).bounds(),
        "Lonar_Lake": ee.Geometry.Point([76.5333, 19.9833]).buffer(2000).bounds(),
        "Shivsagar_Lake": ee.Geometry.Point([73.7666, 17.3833]).buffer(5000).bounds(),
        "Indira_Sagar": ee.Geometry.Point([76.4666, 22.2833]).buffer(10000).bounds(),
        "Nagarjuna_Sagar": ee.Geometry.Point([79.3166, 16.5833]).buffer(10000).bounds(),
        "Bhojtal": ee.Geometry.Point([77.3500, 23.2500]).buffer(5000).bounds(),
        "Hussain_Sagar": ee.Geometry.Point([78.4666, 17.4166]).buffer(3000).bounds(),
        "Pushkar_Lake": ee.Geometry.Point([74.5500, 26.4833]).buffer(2000).bounds(),
        "Nakki_Lake": ee.Geometry.Point([72.7166, 24.6000]).buffer(10000).bounds(),
        "Deepor_Beel": ee.Geometry.Point([91.6666, 26.1166]).buffer(5000).bounds(),
    }

    # 2. Parameters
    start_date = '2023-01-01'
    end_date = '2023-06-30' # Pre-monsoon/Dry season often clearer
    
    output_dir = 'data/raw'
    os.makedirs(output_dir, exist_ok=True)

    for name, roi in rois.items():
        print(f"Fetching Sentinel-2 data for ROI: {name}...")
        
        try:
            # 3. Get Data
            composite_image = get_sentinel2_data(roi, start_date, end_date)
            
            # 4. Export/Download
            output_file = os.path.join(output_dir, f'sentinel2_{name}.tif')
            
            if os.path.exists(output_file):
                 print(f"File {output_file} already exists. Skipping.")
                 continue
                 
            print(f"Downloading image to {output_file}...")
            
            # Scale: 10m for Sentinel-2 (Visible/NIR), 20m for SWIR. 
            # Reducing scale to 30m to avoid file size limits for this demo.
            geemap.ee_export_image(
                composite_image, 
                filename=output_file, 
                scale=30, 
                region=roi, 
                file_per_band=False
            )
            print(f"Download complete for {name}.\n")
        except Exception as e:
             print(f"Failed to process {name}: {e}\n")

if __name__ == "__main__":
    main()

