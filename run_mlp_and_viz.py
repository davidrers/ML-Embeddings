"""
MLP Classification + Embedding Visualization + Sample Efficiency for MLP
Runs on pre-extracted Tessera and AlphaEarth embeddings.
"""
import os, json, time, warnings, sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.manifold import TSNE

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

BASE = Path(r"c:/Users/darey/OneDrive - University of Twente/Documents/ML-Embeddings")
RESULTS = BASE / "results"

CLASS_NAMES = [
    "Cereals & Grains", "Potatoes & Root Veg.", "Vegetables", "Legumes",
    "Onions & Bulbs", "Fruit Trees", "Herbs & Spices", "Oil & Fiber Crops",
    "Seeds & Nursery"
]
CLASS_NAMES_FULL = [
    "Cereals & Grains", "Potatoes & Root Vegetables", "Vegetables", "Legumes",
    "Onions & Bulbs", "Fruit Trees", "Herbs & Spices", "Oil & Fiber Crops",
    "Seeds & Nursery"
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# ═══════════════════════════════════════════════════════════════════════
# MLP Definition
# ═══════════════════════════════════════════════════════════════════════
class CropMLP(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dims=[256, 128, 64], dropout=0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_mlp(X_train, y_train, X_val, y_val, input_dim, num_classes,
              epochs=150, lr=1e-3, batch_size=64, class_weights=None):
    """Train MLP and return model, train/val loss history."""
    model = CropMLP(input_dim, num_classes).to(device)

    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    train_ds = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val_ds = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)

    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):
        # Train
        model.train()
        epoch_loss = 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
        train_losses.append(epoch_loss / len(train_ds))

        # Validate
        model.eval()
        epoch_val = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                epoch_val += criterion(model(xb), yb).item() * len(xb)
        val_loss = epoch_val / len(val_ds)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 25:
                break

    model.load_state_dict(best_state)
    model.to(device)
    return model, train_losses, val_losses


def evaluate_mlp(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        logits = model(torch.FloatTensor(X_test).to(device))
        preds = logits.argmax(dim=1).cpu().numpy()
    return preds


# ═══════════════════════════════════════════════════════════════════════
# Process each model
# ═══════════════════════════════════════════════════════════════════════
all_mlp_metrics = {}

for model_name in ["tessera", "alphaearth"]:
    print(f"\n{'='*60}")
    print(f"  {model_name.upper()}")
    print(f"{'='*60}")

    out_dir = RESULTS / model_name
    emb_df = pd.read_csv(out_dir / "embeddings.csv")
    emb_cols = [c for c in emb_df.columns if c.startswith("emb_")]

    # Drop NaN rows
    valid = emb_df[emb_cols].notna().all(axis=1)
    emb_df = emb_df[valid].reset_index(drop=True)

    # Split: train, validation, test
    train_mask = emb_df["split"] == "train"
    val_mask = emb_df["split"] == "validation"
    test_mask = emb_df["split"] == "test"

    X_train = emb_df.loc[train_mask, emb_cols].values
    y_train = emb_df.loc[train_mask, "class_id"].values - 1  # 0-indexed
    X_val = emb_df.loc[val_mask, emb_cols].values
    y_val = emb_df.loc[val_mask, "class_id"].values - 1
    X_test = emb_df.loc[test_mask, emb_cols].values
    y_test = emb_df.loc[test_mask, "class_id"].values - 1

    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}, Dims: {len(emb_cols)}")

    # Standardize
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # Class weights for imbalance
    class_counts = np.bincount(y_train, minlength=9)
    class_weights = torch.FloatTensor(1.0 / (class_counts + 1e-6))
    class_weights = class_weights / class_weights.sum() * len(class_weights)

    # ── Train MLP ──
    print("Training MLP...")
    t0 = time.time()
    model, train_losses, val_losses = train_mlp(
        X_train_s, y_train, X_val_s, y_val,
        input_dim=len(emb_cols), num_classes=9,
        class_weights=class_weights
    )
    elapsed = time.time() - t0
    print(f"  Training took {elapsed:.1f}s, {len(train_losses)} epochs")

    # ── Plot loss curves ──
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(train_losses, label="Train Loss", color="#2196F3", linewidth=1.5)
    ax.plot(val_losses, label="Val Loss", color="#FF9800", linewidth=1.5)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title(f"MLP Training — {model_name.capitalize()}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "mlp_loss_curves.png", dpi=150)
    plt.close(fig)
    print(f"  Saved mlp_loss_curves.png")

    # ── Evaluate on test set ──
    y_pred = evaluate_mlp(model, X_test_s, y_test)

    mlp_acc = accuracy_score(y_test, y_pred)
    mlp_f1_macro = f1_score(y_test, y_pred, average="macro")
    mlp_f1_weighted = f1_score(y_test, y_pred, average="weighted")
    print(f"  Test — Acc: {mlp_acc:.4f}, F1-macro: {mlp_f1_macro:.4f}, F1-weighted: {mlp_f1_weighted:.4f}")

    # Classification report
    report = classification_report(
        y_test, y_pred, labels=list(range(9)),
        target_names=CLASS_NAMES_FULL, output_dict=True
    )
    with open(out_dir / "classification_report_mlp.json", "w") as f:
        json.dump(report, f, indent=2)

    # Update metrics summary
    metrics_path = out_dir / "metrics_summary.json"
    with open(metrics_path) as f:
        metrics = json.load(f)
    metrics["mlp"] = {
        "accuracy": round(mlp_acc, 4),
        "f1_macro": round(mlp_f1_macro, 4),
        "f1_weighted": round(mlp_f1_weighted, 4)
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    all_mlp_metrics[model_name] = metrics["mlp"]

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=list(range(9)))
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"MLP Confusion Matrix — {model_name.capitalize()}")
    plt.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_mlp.png", dpi=150)
    plt.close(fig)
    print(f"  Saved confusion_matrix_mlp.png")


# ═══════════════════════════════════════════════════════════════════════
# SAMPLE EFFICIENCY — MLP
# ═══════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("  SAMPLE EFFICIENCY — MLP")
print(f"{'='*60}")

fractions = [0.10, 0.25, 0.50, 0.75, 1.00]
seeds = [42, 123, 456, 789, 1024]
se_results = {}

for model_name in ["tessera", "alphaearth"]:
    print(f"\n--- {model_name.upper()} ---")
    out_dir = RESULTS / model_name
    emb_df = pd.read_csv(out_dir / "embeddings.csv")
    emb_cols = [c for c in emb_df.columns if c.startswith("emb_")]
    valid = emb_df[emb_cols].notna().all(axis=1)
    emb_df = emb_df[valid].reset_index(drop=True)

    trainval_mask = emb_df["split"].isin(["train", "validation"])
    test_mask = emb_df["split"] == "test"

    X_pool = emb_df.loc[trainval_mask, emb_cols].values
    y_pool = emb_df.loc[trainval_mask, "class_id"].values - 1
    X_test = emb_df.loc[test_mask, emb_cols].values
    y_test = emb_df.loc[test_mask, "class_id"].values - 1

    # For MLP we need a val split from the pool — use 20% of subsample
    se_results[model_name] = {}

    for frac in fractions:
        print(f"  Fraction {frac:.0%}...", end=" ", flush=True)
        frac_results = []

        for seed in seeds:
            np.random.seed(seed)
            torch.manual_seed(seed)

            if frac < 1.0:
                sss = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=seed)
                idx, _ = next(sss.split(X_pool, y_pool))
            else:
                idx = np.arange(len(X_pool))

            X_sub = X_pool[idx]
            y_sub = y_pool[idx]

            # Split subsample into 80% train / 20% val
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
            tr_idx, va_idx = next(sss2.split(X_sub, y_sub))

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_sub[tr_idx])
            X_va = scaler.transform(X_sub[va_idx])
            X_te = scaler.transform(X_test)

            class_counts = np.bincount(y_sub[tr_idx], minlength=9)
            cw = torch.FloatTensor(1.0 / (class_counts + 1e-6))
            cw = cw / cw.sum() * 9

            model_mlp, _, _ = train_mlp(
                X_tr, y_sub[tr_idx], X_va, y_sub[va_idx],
                input_dim=X_tr.shape[1], num_classes=9,
                epochs=100, class_weights=cw
            )
            y_pred = evaluate_mlp(model_mlp, X_te, y_test)

            frac_results.append({
                "accuracy": accuracy_score(y_test, y_pred),
                "f1_macro": f1_score(y_test, y_pred, average="macro"),
                "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
                "n_train": len(tr_idx),
                "seed": seed
            })

        se_results[model_name][str(frac)] = frac_results
        accs = [r["f1_macro"] for r in frac_results]
        print(f"F1-macro: {np.mean(accs):.3f} ± {np.std(accs):.3f}")

# Save MLP sample efficiency results
with open(RESULTS / "sample_efficiency_mlp_results.json", "w") as f:
    json.dump(se_results, f, indent=2)
print("Saved sample_efficiency_mlp_results.json")


# ═══════════════════════════════════════════════════════════════════════
# COMBINED SAMPLE EFFICIENCY PLOT (SVM + XGB + MLP)
# ═══════════════════════════════════════════════════════════════════════
print("\nGenerating combined sample efficiency plots...")

# Load existing SVM/XGB results
with open(RESULTS / "sample_efficiency_results.json") as f:
    se_old = json.load(f)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for ax_idx, metric in enumerate(["f1_macro", "accuracy"]):
    ax = axes[ax_idx]
    title = "F1 Macro" if metric == "f1_macro" else "Accuracy"

    for model_name, color in [("Tessera", "#2196F3"), ("AlphaEarth", "#FF9800")]:
        for clf, style, data_src in [
            ("SVM", "-", se_old), ("XGBoost", "--", se_old), ("MLP", "-.", se_results)
        ]:
            key = model_name if clf != "MLP" else model_name.lower()
            clf_key = clf if clf != "XGBoost" else "XGBoost"

            means, stds, xs = [], [], []
            for frac in fractions:
                frac_key = f"{frac:.2f}" if clf == "MLP" else f"{frac}"
                if clf == "MLP":
                    # MLP results use lowercase model name
                    entries = data_src.get(model_name.lower(), {}).get(frac_key, [])
                else:
                    entries = data_src.get(model_name, {}).get(frac_key, {}).get(clf, [])

                if entries:
                    vals = [e[metric] for e in entries]
                    means.append(np.mean(vals))
                    stds.append(np.std(vals))
                    xs.append(frac)

            if means:
                means, stds = np.array(means), np.array(stds)
                label = f"{model_name} {clf}"
                ax.plot(xs, means, style, color=color, linewidth=2,
                        label=label, alpha=0.9 if style == "-" else 0.7)
                ax.fill_between(xs, means - stds, means + stds, color=color, alpha=0.08)

    ax.set_xlabel("Training Fraction", fontsize=12)
    ax.set_ylabel(title, fontsize=12)
    ax.set_title(f"Sample Efficiency — {title}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    ax.set_xticks(fractions)
    ax.set_xticklabels(["10%", "25%", "50%", "75%", "100%"])

plt.tight_layout()
fig.savefig(RESULTS / "sample_efficiency_all_classifiers.png", dpi=150)
plt.close(fig)
print("Saved sample_efficiency_all_classifiers.png")


# ═══════════════════════════════════════════════════════════════════════
# EMBEDDING SPACE VISUALIZATION (t-SNE)
# ═══════════════════════════════════════════════════════════════════════
print("\nGenerating embedding space visualizations...")

# Color map for 9 classes
cmap = plt.cm.get_cmap("tab10", 9)
class_colors = [cmap(i) for i in range(9)]

fig, axes = plt.subplots(1, 2, figsize=(20, 9))

for ax_idx, model_name in enumerate(["tessera", "alphaearth"]):
    ax = axes[ax_idx]
    emb_df = pd.read_csv(RESULTS / model_name / "embeddings.csv")
    emb_cols = [c for c in emb_df.columns if c.startswith("emb_")]
    valid = emb_df[emb_cols].notna().all(axis=1)
    emb_df = emb_df[valid].reset_index(drop=True)

    X = emb_df[emb_cols].values
    y = emb_df["class_id"].values - 1

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    print(f"  t-SNE for {model_name}...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    X_2d = tsne.fit_transform(X_s)

    for c in range(9):
        mask = y == c
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=[class_colors[c]], s=8,
                   alpha=0.5, label=CLASS_NAMES[c])

    ax.set_title(f"{model_name.capitalize()} — t-SNE", fontsize=14, fontweight="bold")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(fontsize=7, markerscale=3, loc="best")

plt.suptitle("Embedding Space Visualization", fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(RESULTS / "comparison_embedding_space_tsne.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved comparison_embedding_space_tsne.png")


# ═══════════════════════════════════════════════════════════════════════
# INFERENCE MAP — Correct vs Misclassified in embedding space
# ═══════════════════════════════════════════════════════════════════════
print("\nGenerating inference maps...")

fig, axes = plt.subplots(2, 2, figsize=(20, 18))

for col, model_name in enumerate(["tessera", "alphaearth"]):
    emb_df = pd.read_csv(RESULTS / model_name / "embeddings.csv")
    emb_cols = [c for c in emb_df.columns if c.startswith("emb_")]
    valid = emb_df[emb_cols].notna().all(axis=1)
    emb_df = emb_df[valid].reset_index(drop=True)

    test_mask = emb_df["split"] == "test"
    X_test_raw = emb_df.loc[test_mask, emb_cols].values
    y_test_raw = emb_df.loc[test_mask, "class_id"].values - 1

    scaler = StandardScaler()
    scaler.fit(emb_df[emb_cols].values)
    X_test_s = scaler.transform(X_test_raw)

    # Load SVM predictions (best model)
    with open(RESULTS / model_name / "classification_report_svm.json") as f:
        svm_report = json.load(f)

    # Re-run SVM to get predictions for the map
    from sklearn.svm import SVC
    trainval_mask = emb_df["split"].isin(["train", "validation"])
    X_tv = scaler.transform(emb_df.loc[trainval_mask, emb_cols].values)
    y_tv = emb_df.loc[trainval_mask, "class_id"].values - 1

    best_C = 1 if model_name == "tessera" else 10
    svm = SVC(kernel="rbf", C=best_C, gamma=0.01, class_weight="balanced", random_state=42)
    svm.fit(X_tv, y_tv)
    y_pred_svm = svm.predict(X_test_s)

    # t-SNE on test set only
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    X_2d = tsne.fit_transform(X_test_s)

    correct = y_pred_svm == y_test_raw

    # Top row: colored by true class
    ax = axes[0, col]
    for c in range(9):
        mask = y_test_raw == c
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=[class_colors[c]], s=15,
                   alpha=0.6, label=CLASS_NAMES[c])
    ax.set_title(f"{model_name.capitalize()} — Test Set (True Classes)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=6, markerscale=2)

    # Bottom row: correct (green) vs misclassified (red)
    ax = axes[1, col]
    ax.scatter(X_2d[correct, 0], X_2d[correct, 1], c="green", s=12, alpha=0.4, label=f"Correct ({correct.sum()})")
    ax.scatter(X_2d[~correct, 0], X_2d[~correct, 1], c="red", s=20, alpha=0.7,
              marker="x", label=f"Misclassified ({(~correct).sum()})")
    acc = correct.mean()
    ax.set_title(f"{model_name.capitalize()} — SVM Inference (Acc={acc:.1%})", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, markerscale=2)

plt.suptitle("Embedding Space: True Classes vs SVM Predictions", fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()
fig.savefig(RESULTS / "comparison_inference_map.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved comparison_inference_map.png")


# ═══════════════════════════════════════════════════════════════════════
# UMAP visualization
# ═══════════════════════════════════════════════════════════════════════
try:
    import umap
    print("\nGenerating UMAP visualizations...")
    fig, axes = plt.subplots(1, 2, figsize=(20, 9))

    for ax_idx, model_name in enumerate(["tessera", "alphaearth"]):
        ax = axes[ax_idx]
        emb_df = pd.read_csv(RESULTS / model_name / "embeddings.csv")
        emb_cols = [c for c in emb_df.columns if c.startswith("emb_")]
        valid = emb_df[emb_cols].notna().all(axis=1)
        emb_df = emb_df[valid].reset_index(drop=True)

        X = StandardScaler().fit_transform(emb_df[emb_cols].values)
        y = emb_df["class_id"].values - 1

        print(f"  UMAP for {model_name}...")
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        X_2d = reducer.fit_transform(X)

        for c in range(9):
            mask = y == c
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=[class_colors[c]], s=8,
                       alpha=0.5, label=CLASS_NAMES[c])

        ax.set_title(f"{model_name.capitalize()} — UMAP", fontsize=14, fontweight="bold")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.legend(fontsize=7, markerscale=3, loc="best")

    plt.suptitle("Embedding Space Visualization (UMAP)", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(RESULTS / "comparison_embedding_space_umap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved comparison_embedding_space_umap.png")
except ImportError:
    print("umap-learn not installed, skipping UMAP visualization")


print("\n" + "="*60)
print("  ALL DONE")
print("="*60)
for mn, m in all_mlp_metrics.items():
    print(f"  {mn}: Acc={m['accuracy']:.4f}, F1-macro={m['f1_macro']:.4f}, F1-weighted={m['f1_weighted']:.4f}")
