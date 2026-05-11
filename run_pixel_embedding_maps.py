"""
Pixel-Level Embedding Map: Tessera (128-dim) at 10m resolution.
PCA to RGB visualization showing spatial texture of raw embeddings.
"""
import os
# Fix PROJ database conflict: PostgreSQL 18 ships an older proj.db (v2) that GDAL/rasterio
# picks up before its own bundled one (v5). Point PROJ_DATA to rasterio's copy.
os.environ["PROJ_DATA"] = r"C:\Users\darey\AppData\Local\pypoetry\Cache\virtualenvs\ex7-Kjj2zdUm-py3.11\Lib\site-packages\rasterio\proj_data"
os.environ["PROJ_LIB"] = os.environ["PROJ_DATA"]

import numpy as np
import geopandas as gpd
import warnings
from pathlib import Path
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

RESULTS = Path(r"c:/Users/darey/OneDrive - University of Twente/Documents/ML-Embeddings/results")
GPKG = Path(r"c:/Users/darey/OneDrive - University of Twente/Documents/ML-Embeddings/commercial_crops_ml_ready.gpkg")

# Study area bounding box (EPSG:4326)
gdf = gpd.read_file(GPKG)
bounds = gdf.total_bounds  # minx, miny, maxx, maxy
BUFFER = 0.005
BBOX = (bounds[0] - BUFFER, bounds[1] - BUFFER, bounds[2] + BUFFER, bounds[3] + BUFFER)
print(f"Study area bbox: {BBOX}")


def pca_to_rgb(mosaic_3d, n_components=3):
    """PCA->RGB with percentile clipping for a (H, W, D) embedding mosaic."""
    H, W, D = mosaic_3d.shape
    flat = mosaic_3d.reshape(-1, D)

    # Mask invalid pixels (NaN or all-zero)
    valid = np.isfinite(flat).all(axis=1) & (np.abs(flat).sum(axis=1) > 0)
    print(f"  Valid pixels: {valid.sum():,} / {len(valid):,}")

    pca = PCA(n_components=n_components, random_state=42)
    valid_data = flat[valid]
    # Subsample for PCA fitting if too many pixels (memory)
    MAX_FIT = 500_000
    if len(valid_data) > MAX_FIT:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(valid_data), MAX_FIT, replace=False)
        pca.fit(valid_data[idx])
        print(f"  PCA fit on {MAX_FIT:,} subsampled pixels")
    else:
        pca.fit(valid_data)
    pca_valid = pca.transform(valid_data)
    print(f"  PCA explained variance: {pca.explained_variance_ratio_}")

    # Percentile clipping
    rgb_valid = np.zeros_like(pca_valid)
    for i in range(n_components):
        col = pca_valid[:, i]
        p2, p98 = np.percentile(col, [2, 98])
        col = np.clip(col, p2, p98)
        rgb_valid[:, i] = (col - p2) / (p98 - p2 + 1e-8)

    # Reconstruct full image (invalid pixels = white background)
    rgb_flat = np.ones((H * W, 3), dtype=np.float32)
    rgb_flat[valid] = rgb_valid.astype(np.float32)
    return rgb_flat.reshape(H, W, 3)


# ===================================================================
# TESSERA: fetch_mosaic_for_region
# ===================================================================
print("\n--- Tessera ---")
print("Fetching Tessera embedding mosaic...")
from geotessera import GeoTessera
gt = GeoTessera()
tess_mosaic, tess_transform, tess_crs = gt.fetch_mosaic_for_region(
    BBOX, year=2023, target_crs="EPSG:4326"
)
print(f"Tessera mosaic shape: {tess_mosaic.shape}, CRS: {tess_crs}")
print("Computing PCA->RGB for Tessera...")
tess_rgb = pca_to_rgb(tess_mosaic)
print(f"Tessera RGB shape: {tess_rgb.shape}")


# ===================================================================
# FIGURE: Tessera pixel-level embedding map
# ===================================================================
print("\nCreating figure...")

fig, ax = plt.subplots(1, 1, figsize=(14, 12))

# Compute extent for imshow [left, right, bottom, top]
H, W = tess_rgb.shape[:2]
left = tess_transform.c
top = tess_transform.f
right = left + W * tess_transform.a
bottom = top + H * tess_transform.e  # transform.e is negative
extent = [left, right, bottom, top]

ax.imshow(tess_rgb, extent=extent, origin='upper', interpolation='nearest')

# Overlay field boundaries
gdf.boundary.plot(ax=ax, color='white', linewidth=0.15, alpha=0.6)

ax.set_xlim(BBOX[0], BBOX[2])
ax.set_ylim(BBOX[1], BBOX[3])
ax.set_title(
    "Tessera (128-dim) - Pixel Embeddings (PCA to RGB, 10m resolution)\n"
    "Similar colors = similar embeddings",
    fontsize=14, fontweight="bold"
)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")

plt.tight_layout()
fig.savefig(RESULTS / "pixel_embedding_map.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved pixel_embedding_map.png")
print("Done!")
