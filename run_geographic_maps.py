"""
Geographic Maps: Inference, Prediction, and Embedding visualizations on real maps.
"""
import numpy as np, pandas as pd, geopandas as gpd, warnings
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import contextily as ctx

warnings.filterwarnings("ignore")
RESULTS = Path(r"c:/Users/darey/OneDrive - University of Twente/Documents/ML-Embeddings/results")
GPKG = Path(r"c:/Users/darey/OneDrive - University of Twente/Documents/ML-Embeddings/commercial_crops_ml_ready.gpkg")

CLASS_NAMES = [
    "Cereals & Grains", "Potatoes & Root Veg.", "Vegetables", "Legumes",
    "Onions & Bulbs", "Fruit Trees", "Herbs & Spices", "Oil & Fiber", "Seeds & Nursery"
]
cmap9 = plt.cm.get_cmap("tab10", 9)
class_colors = [cmap9(i) for i in range(9)]

# Load GPKG
gdf = gpd.read_file(GPKG)
print(f"GPKG: {len(gdf)} fields, CRS: {gdf.crs}")

# ═══════════════════════════════════════════════════════════════════════
# Prepare data for both models
# ═══════════════════════════════════════════════════════════════════════
model_data = {}
for model_name in ["tessera", "alphaearth"]:
    emb_df = pd.read_csv(RESULTS / model_name / "embeddings.csv")
    emb_cols = [c for c in emb_df.columns if c.startswith("emb_")]
    valid = emb_df[emb_cols].notna().all(axis=1)
    emb_df = emb_df[valid].reset_index(drop=True)

    # Join with geometries
    merged = gdf.merge(emb_df[["cropfield", "split"] + emb_cols], on="cropfield", suffixes=("_gpkg", ""))

    # Train SVM
    trainval = merged[merged["split"].isin(["train", "validation"])]
    test = merged[merged["split"] == "test"]

    scaler = StandardScaler()
    X_tv = scaler.fit_transform(trainval[emb_cols].values)
    y_tv = trainval["class_id"].values - 1
    X_test = scaler.transform(test[emb_cols].values)
    y_test = test["class_id"].values - 1

    best_C = 1 if model_name == "tessera" else 10
    svm = SVC(kernel="rbf", C=best_C, gamma=0.01, class_weight="balanced", random_state=42)
    svm.fit(X_tv, y_tv)

    # Predict all
    X_all = scaler.transform(merged[emb_cols].values)
    y_pred_all = svm.predict(X_all)
    merged["pred_class"] = y_pred_all
    merged["correct"] = (merged["class_id"].values - 1) == y_pred_all

    # PCA -> RGB
    pca = PCA(n_components=3, random_state=42)
    pca_vals = pca.fit_transform(X_all)
    for i in range(3):
        col = pca_vals[:, i]
        p2, p98 = np.percentile(col, [2, 98])
        col = np.clip(col, p2, p98)
        pca_vals[:, i] = (col - p2) / (p98 - p2 + 1e-8)
    merged["pca_r"] = pca_vals[:, 0]
    merged["pca_g"] = pca_vals[:, 1]
    merged["pca_b"] = pca_vals[:, 2]

    model_data[model_name] = merged.copy()
    test_acc = merged.loc[merged["split"] == "test", "correct"].mean()
    print(f"{model_name}: test acc = {test_acc:.3f}")

# Reproject to 3857 for basemap
for mn in model_data:
    model_data[mn] = model_data[mn].to_crs(epsg=3857)


# ═══════════════════════════════════════════════════════════════════════
# FIGURE 1: Geographic Inference Maps (2x2)
# ═══════════════════════════════════════════════════════════════════════
print("Creating geographic inference maps...")
fig, axes = plt.subplots(2, 2, figsize=(22, 20))

for col_idx, model_name in enumerate(["tessera", "alphaearth"]):
    df = model_data[model_name]
    test_df = df[df["split"] == "test"].copy()
    nontst = df[df["split"] != "test"].copy()

    # Top: test fields by TRUE class
    ax = axes[0, col_idx]
    nontst.plot(ax=ax, color="#e0e0e0", edgecolor="#cccccc", linewidth=0.3)
    for c in range(9):
        sub = test_df[test_df["class_id"] == c + 1]
        if len(sub) > 0:
            sub.plot(ax=ax, color=class_colors[c], edgecolor="black", linewidth=0.4)
    try:
        ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron, zoom=12, alpha=0.4)
    except Exception as e:
        print(f"  Basemap failed: {e}")
    ax.set_title(f"{model_name.capitalize()} -- Test Set (True Classes)", fontsize=14, fontweight="bold")
    ax.set_axis_off()

    # Bottom: correct vs misclassified
    ax = axes[1, col_idx]
    nontst.plot(ax=ax, color="#e0e0e0", edgecolor="#cccccc", linewidth=0.3)
    correct_df = test_df[test_df["correct"]]
    wrong_df = test_df[~test_df["correct"]]
    correct_df.plot(ax=ax, color="#4CAF50", edgecolor="#388E3C", linewidth=0.3, alpha=0.7)
    wrong_df.plot(ax=ax, color="#F44336", edgecolor="#B71C1C", linewidth=0.6, alpha=0.9)
    try:
        ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron, zoom=12, alpha=0.4)
    except Exception as e:
        print(f"  Basemap failed: {e}")
    acc = test_df["correct"].mean()
    ax.set_title(f"{model_name.capitalize()} -- SVM Inference (Acc={acc:.1%})", fontsize=14, fontweight="bold")
    ax.legend(handles=[
        Patch(facecolor="#4CAF50", label=f"Correct ({correct_df.shape[0]})"),
        Patch(facecolor="#F44336", label=f"Wrong ({wrong_df.shape[0]})")
    ], loc="lower right", fontsize=10)
    ax.set_axis_off()

# Legend for top row
legend_patches = [Patch(facecolor=class_colors[i], label=CLASS_NAMES[i]) for i in range(9)]
fig.legend(handles=legend_patches, loc="lower center", ncol=5, fontsize=10,
           bbox_to_anchor=(0.5, -0.02), frameon=True)

plt.suptitle("Geographic Inference Maps", fontsize=18, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.03, 1, 0.96])
fig.savefig(RESULTS / "geographic_inference_map.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved geographic_inference_map.png")


# ═══════════════════════════════════════════════════════════════════════
# FIGURE 2: Geographic Prediction Maps (1x2)
# ═══════════════════════════════════════════════════════════════════════
print("Creating geographic prediction maps...")
fig, axes = plt.subplots(1, 2, figsize=(22, 11))

for col_idx, model_name in enumerate(["tessera", "alphaearth"]):
    ax = axes[col_idx]
    df = model_data[model_name]

    for c in range(9):
        sub = df[df["pred_class"] == c]
        if len(sub) > 0:
            test_sub = sub[sub["split"] == "test"]
            train_sub = sub[sub["split"] != "test"]
            if len(train_sub) > 0:
                train_sub.plot(ax=ax, color=class_colors[c], edgecolor="white", linewidth=0.2, alpha=0.8)
            if len(test_sub) > 0:
                test_sub.plot(ax=ax, color=class_colors[c], edgecolor="black", linewidth=0.8, alpha=0.95)
    try:
        ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron, zoom=12, alpha=0.3)
    except Exception as e:
        print(f"  Basemap failed: {e}")
    ax.set_title(f"{model_name.capitalize()} -- All Fields (SVM Predicted Class)", fontsize=14, fontweight="bold")
    ax.set_axis_off()

legend_patches = [Patch(facecolor=class_colors[i], label=CLASS_NAMES[i]) for i in range(9)]
legend_patches.append(Patch(facecolor="none", edgecolor="black", linewidth=1.5, label="Test set (thick border)"))
fig.legend(handles=legend_patches, loc="lower center", ncol=5, fontsize=10,
           bbox_to_anchor=(0.5, -0.04), frameon=True)
plt.suptitle("Geographic Prediction Maps", fontsize=18, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.05, 1, 0.96])
fig.savefig(RESULTS / "geographic_prediction_map.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved geographic_prediction_map.png")


# ═══════════════════════════════════════════════════════════════════════
# FIGURE 3: Geographic Embedding Maps (PCA->RGB, 1x2)
# ═══════════════════════════════════════════════════════════════════════
print("Creating geographic embedding maps...")
fig, axes = plt.subplots(1, 2, figsize=(22, 11))

for col_idx, model_name in enumerate(["tessera", "alphaearth"]):
    ax = axes[col_idx]
    df = model_data[model_name]

    # Build array of RGB colors for all fields
    rgb_colors = list(zip(df["pca_r"], df["pca_g"], df["pca_b"]))

    # Plot all at once with facecolors
    df.plot(ax=ax, color=rgb_colors, edgecolor="none", linewidth=0)
    try:
        ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron, zoom=12, alpha=0.3)
    except Exception as e:
        print(f"  Basemap failed: {e}")
    ax.set_title(f"{model_name.capitalize()} -- Embedding Space (PCA to RGB)", fontsize=14, fontweight="bold")
    ax.set_axis_off()

plt.suptitle(
    "Geographic Embedding Maps\n(PCA of embeddings mapped to RGB -- similar colors = similar embeddings)",
    fontsize=16, fontweight="bold", y=1.0
)
plt.tight_layout()
fig.savefig(RESULTS / "geographic_embedding_map.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved geographic_embedding_map.png")

print("\nAll geographic maps done!")
