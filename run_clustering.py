"""
K-means clustering analysis on Tessera (128-dim) and AlphaEarth (64-dim) embeddings.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score, adjusted_rand_score, normalized_mutual_info_score,
    homogeneity_completeness_v_measure
)
from scipy.stats import entropy as scipy_entropy

# ── Setup ──────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(BASE, "results", "clustering")
os.makedirs(OUT, exist_ok=True)

COLOR_T = "#2196F3"   # Tessera
COLOR_A = "#FF9800"   # AlphaEarth

CLASS_NAMES = {
    1: "Cereals & Grains",
    2: "Potatoes & Root Vegetables",
    3: "Vegetables",
    4: "Legumes",
    5: "Onions & Bulbs",
    6: "Fruit Trees",
    7: "Herbs & Spices",
    8: "Oil & Fiber Crops",
    9: "Seeds & Nursery",
}

# ── Load data ──────────────────────────────────────────────────────────────────
print("Loading data...")
df_t = pd.read_csv(os.path.join(BASE, "results", "tessera", "embeddings.csv"))
df_a = pd.read_csv(os.path.join(BASE, "results", "alphaearth", "embeddings.csv"))

emb_cols_t = [c for c in df_t.columns if c.startswith("emb_")]
emb_cols_a = [c for c in df_a.columns if c.startswith("emb_")]

X_t_raw = df_t[emb_cols_t].values
X_a_raw = df_a[emb_cols_a].values
y_true  = df_t["class_id"].values

print(f"Tessera:    {X_t_raw.shape[0]} samples, {X_t_raw.shape[1]} dims")
print(f"AlphaEarth: {X_a_raw.shape[0]} samples, {X_a_raw.shape[1]} dims")

# StandardScaler fit on all data
scaler_t = StandardScaler().fit(X_t_raw)
scaler_a = StandardScaler().fit(X_a_raw)
X_t = scaler_t.transform(X_t_raw)
X_a = scaler_a.transform(X_a_raw)

# ── 1 & 2. Silhouette + Elbow ─────────────────────────────────────────────────
K_range = range(2, 21)
results = {
    "tessera":    {"sil": [], "inertia": []},
    "alphaearth": {"sil": [], "inertia": []},
}

print("Running K-means for K=2..20 ...")
for k in K_range:
    print(f"  K={k}")
    for label, X in [("tessera", X_t), ("alphaearth", X_a)]:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        preds = km.fit_predict(X)
        results[label]["sil"].append(silhouette_score(X, preds))
        results[label]["inertia"].append(float(km.inertia_))

# Silhouette curve
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(list(K_range), results["tessera"]["sil"],   "o-", color=COLOR_T, label="Tessera (128-d)", linewidth=2)
ax.plot(list(K_range), results["alphaearth"]["sil"], "s-", color=COLOR_A, label="AlphaEarth (64-d)", linewidth=2)
ax.axvline(x=9, color="grey", linestyle="--", alpha=0.6, label="K=9 (true classes)")
ax.set_xlabel("Number of clusters (K)", fontsize=12)
ax.set_ylabel("Silhouette score", fontsize=12)
ax.set_title("Silhouette Analysis", fontsize=14, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "silhouette_curve.png"), dpi=200)
plt.close(fig)
print("  -> silhouette_curve.png saved")

# Elbow plot
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(list(K_range), results["tessera"]["inertia"],   "o-", color=COLOR_T, label="Tessera (128-d)", linewidth=2)
ax.plot(list(K_range), results["alphaearth"]["inertia"], "s-", color=COLOR_A, label="AlphaEarth (64-d)", linewidth=2)
ax.axvline(x=9, color="grey", linestyle="--", alpha=0.6, label="K=9 (true classes)")
ax.set_xlabel("Number of clusters (K)", fontsize=12)
ax.set_ylabel("Inertia (within-cluster sum of squares)", fontsize=12)
ax.set_title("Elbow Plot", fontsize=14, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "elbow_plot.png"), dpi=200)
plt.close(fig)
print("  -> elbow_plot.png saved")

# ── 3. K=9 Analysis ───────────────────────────────────────────────────────────
print("K=9 analysis...")

metrics_all = {}

for model_label, X, color in [("tessera", X_t, COLOR_T), ("alphaearth", X_a, COLOR_A)]:
    km9 = KMeans(n_clusters=9, random_state=42, n_init=10)
    preds = km9.fit_predict(X)

    ari = adjusted_rand_score(y_true, preds)
    nmi = normalized_mutual_info_score(y_true, preds)
    hom, comp, vm = homogeneity_completeness_v_measure(y_true, preds)

    # Per-cluster entropy
    cluster_entropies = []
    cluster_class_dist = {}  # cluster -> {class_id: count}
    for c in range(9):
        mask = preds == c
        classes_in_cluster = y_true[mask]
        counts = np.bincount(classes_in_cluster, minlength=10)[1:]  # class 1-9
        prob = counts / counts.sum() if counts.sum() > 0 else counts
        ent = float(scipy_entropy(prob, base=2))
        cluster_entropies.append(ent)
        cluster_class_dist[c] = counts.tolist()

    metrics_all[model_label] = {
        "ARI": round(ari, 4),
        "NMI": round(nmi, 4),
        "Homogeneity": round(hom, 4),
        "Completeness": round(comp, 4),
        "V-measure": round(vm, 4),
        "cluster_entropies": [round(e, 4) for e in cluster_entropies],
        "mean_entropy": round(float(np.mean(cluster_entropies)), 4),
    }

    print(f"  {model_label}: ARI={ari:.4f}  NMI={nmi:.4f}  V={vm:.4f}  mean_entropy={np.mean(cluster_entropies):.4f}")

    # ── Stacked bar chart for cluster impurity ─────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    class_colors = plt.cm.Set3(np.linspace(0, 1, 9))
    bottom = np.zeros(9)
    cluster_totals = np.array([sum(cluster_class_dist[c]) for c in range(9)])

    for cls_idx in range(9):
        vals = np.array([cluster_class_dist[c][cls_idx] for c in range(9)])
        pcts = vals / cluster_totals * 100
        ax.bar(
            range(9), pcts, bottom=bottom, color=class_colors[cls_idx],
            label=CLASS_NAMES[cls_idx + 1], edgecolor="white", linewidth=0.5
        )
        bottom += pcts

    # Annotate entropy on top of each bar
    for c in range(9):
        ax.text(c, 102, f"H={cluster_entropies[c]:.2f}", ha="center", va="bottom", fontsize=8, fontstyle="italic")

    ax.set_xlabel("Cluster", fontsize=12)
    ax.set_ylabel("Class composition (%)", fontsize=12)
    ax.set_title(f"Cluster Impurity — {model_label.capitalize()}", fontsize=14, fontweight="bold")
    ax.set_xticks(range(9))
    ax.set_xticklabels([f"C{i}" for i in range(9)])
    ax.set_ylim(0, 115)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, title="True class")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"cluster_impurity_{model_label}.png"), dpi=200)
    plt.close(fig)
    print(f"  -> cluster_impurity_{model_label}.png saved")

# ── 4. Save metrics JSON ──────────────────────────────────────────────────────
metrics_json = {
    "silhouette_scores": {
        "K_range": list(K_range),
        "tessera": results["tessera"]["sil"],
        "alphaearth": results["alphaearth"]["sil"],
    },
    "inertia": {
        "K_range": list(K_range),
        "tessera": results["tessera"]["inertia"],
        "alphaearth": results["alphaearth"]["inertia"],
    },
    "k9_metrics": metrics_all,
}

with open(os.path.join(OUT, "clustering_metrics.json"), "w") as f:
    json.dump(metrics_json, f, indent=2)
print("  -> clustering_metrics.json saved")

# ── Comparison bar chart ──────────────────────────────────────────────────────
compare_metrics = ["ARI", "NMI", "V-measure"]
vals_t = [metrics_all["tessera"][m] for m in compare_metrics]
vals_a = [metrics_all["alphaearth"][m] for m in compare_metrics]

x = np.arange(len(compare_metrics))
width = 0.32

fig, ax = plt.subplots(figsize=(7, 5))
bars_t = ax.bar(x - width/2, vals_t, width, color=COLOR_T, label="Tessera (128-d)", edgecolor="white")
bars_a = ax.bar(x + width/2, vals_a, width, color=COLOR_A, label="AlphaEarth (64-d)", edgecolor="white")

# Value labels
for bars in [bars_t, bars_a]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.008, f"{h:.3f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")

ax.set_ylabel("Score", fontsize=12)
ax.set_title("Clustering Quality — K=9", fontsize=14, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(compare_metrics, fontsize=12)
ax.set_ylim(0, max(max(vals_t), max(vals_a)) * 1.18)
ax.legend(fontsize=10)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "clustering_comparison.png"), dpi=200)
plt.close(fig)
print("  -> clustering_comparison.png saved")

print("\nDone. All outputs in:", OUT)
