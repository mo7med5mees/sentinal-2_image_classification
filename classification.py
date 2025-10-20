import rasterio
import geopandas as gpd
import numpy as np
from rasterio.mask import mask
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# ----------------------------------------------------
# 1️⃣  Load Sentinel-2 bands (Blue, Green, Red, NIR)
# ----------------------------------------------------
band_paths = ['B2.tif', 'B3.tif', 'B4.tif', 'B8.tif']  
bands = []
meta = None

for bp in band_paths:
    with rasterio.open(bp) as src:
        if meta is None:
            meta = src.meta.copy()
        bands.append(src.read(1))
        
stack = np.stack(bands)  # shape: (4, H, W)
meta.update(count=1, dtype='uint8')

# ----------------------------------------------------
# 2️⃣  Read training polygons
# ----------------------------------------------------
train_gdf = gpd.read_file('training_polygons.shp')

# The column that has class labels (0-3)
class_field = 'class'   # change if different name

# ----------------------------------------------------
# 3️⃣  Sample pixels under polygons
# ----------------------------------------------------
X_list = []
y_list = []

for _, row in train_gdf.iterrows():
    geom = [row.geometry]
    label = row[class_field]
    out_image, out_transform = mask(dataset=rasterio.open(band_paths[0]),
                                    shapes=geom, crop=True)
    mask_array, _ = mask(dataset=rasterio.open(band_paths[0]),
                         shapes=geom, crop=True)
    # sample all bands for this polygon
    mask_pixels = []
    for b in bands:
        out, _ = mask(dataset=rasterio.open(bp), shapes=geom, crop=True)
        mask_pixels.append(out)
    # Instead of rereading, we’ll extract from stack directly
    out_image, _ = mask(dataset=rasterio.open(band_paths[0]),
                        shapes=geom, crop=True)
    window = out_image.shape[1:]
    for i in range(len(bands)):
        with rasterio.open(band_paths[i]) as src:
            out, _ = mask(src, geom, crop=True)
            if i == 0:
                rows, cols = np.where(out[0] > -9999)
                samples = np.column_stack([out[0][rows, cols]])
            else:
                samples = np.column_stack((samples, out[0][rows, cols]))
    X_list.append(samples)
    y_list.append(np.full(samples.shape[0], label))

X = np.vstack(X_list)
y = np.hstack(y_list)

print(f"Training samples: {X.shape}, labels: {np.unique(y)}")

# ----------------------------------------------------
# 4️⃣  Train RandomForest
# ----------------------------------------------------
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X, y)
joblib.dump(clf, 'rf_model.pkl')
print("✅ Model trained and saved as rf_model.pkl")

# ----------------------------------------------------
# 5️⃣  Predict on full image
# ----------------------------------------------------
H, W = stack.shape[1], stack.shape[2]
flat_pixels = stack.reshape(4, -1).T
pred = clf.predict(flat_pixels)
pred_img = pred.reshape(H, W).astype('uint8')

# ----------------------------------------------------
# 6️⃣  Save classified map
# ----------------------------------------------------
meta.update(count=1)
with rasterio.open('classified_map.tif', 'w', **meta) as dst:
    dst.write(pred_img, 1)
print("✅ classified_map.tif saved!")

# ----------------------------------------------------
# 7️⃣  (Optional) Quick plot
# ----------------------------------------------------
import matplotlib.pyplot as plt
plt.imshow(pred_img, cmap='tab10')
plt.title("Random Forest Land Cover Classification")
plt.show()
