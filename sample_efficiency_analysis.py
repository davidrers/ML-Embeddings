"""
Sample Efficiency Analysis for Tessera and AlphaEarth Embeddings.

For each embedding type, subsample the training pool at various fractions,
train SVM and XGBoost classifiers, and evaluate on the full test set.
Repeat with multiple seeds and report mean +/- std.
"""

import json
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

warnings.filterwarnings("ignore")

# ── Configuration ──────────────────────────────────────────────────────────
BASE = "results"
FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]
SEEDS = [42, 123, 456, 789, 1024]

CONFIGS = {
    "Tessera": {
        "path": f"{BASE}/tessera/embeddings.csv",
        "svm_C": 1,
        "svm_gamma": 0.01,
        "color": "#2196F3",
    },
    "AlphaEarth": {
        "path": f"{BASE}/alphaearth/embeddings.csv",
        "svm_C": 10,
        "svm_gamma": 0.01,
        "color": "#FF9800",
    },
}


def load_data(path):
    df = pd.read_csv(path)
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    # Combine train + validation as the full training pool
    train_mask = df["split"].isin(["train", "validation"])
    test_mask = df["split"] == "test"

    X_pool = df.loc[train_mask, emb_cols].values
    y_pool = df.loc[train_mask, "class_id"].values
    X_test = df.loc[test_mask, emb_cols].values
    y_test = df.loc[test_mask, "class_id"].values
    return X_pool, y_pool, X_test, y_test


def subsample(X, y, fraction, seed):
    """Stratified subsample of the training pool."""
    if fraction >= 1.0:
        return X, y
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=fraction, random_state=seed)
    idx, _ = next(splitter.split(X, y))
    return X[idx], y[idx]


def evaluate(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


# ── Main loop ──────────────────────────────────────────────────────────────
all_results = {}

for emb_name, cfg in CONFIGS.items():
    print(f"\n{'='*60}")
    print(f"  {emb_name}")
    print(f"{'='*60}")
    X_pool, y_pool, X_test, y_test = load_data(cfg["path"])
    print(f"  Training pool: {X_pool.shape[0]} samples, {X_pool.shape[1]} dims")
    print(f"  Test set:      {X_test.shape[0]} samples")

    emb_results = {}

    for frac in FRACTIONS:
        frac_key = f"{frac:.2f}"
        emb_results[frac_key] = {"SVM": [], "XGBoost": []}

        for seed in SEEDS:
            X_sub, y_sub = subsample(X_pool, y_pool, frac, seed)
            n_train = X_sub.shape[0]

            # Scale
            scaler = StandardScaler()
            X_sub_s = scaler.fit_transform(X_sub)
            X_test_s = scaler.transform(X_test)

            # ── SVM ────────────────────────────────────────────────────
            svm = SVC(
                C=cfg["svm_C"],
                gamma=cfg["svm_gamma"],
                kernel="rbf",
                class_weight="balanced",
                random_state=seed,
            )
            svm.fit(X_sub_s, y_sub)
            y_pred_svm = svm.predict(X_test_s)
            metrics_svm = evaluate(y_test, y_pred_svm)
            metrics_svm["n_train"] = int(n_train)
            metrics_svm["seed"] = seed
            emb_results[frac_key]["SVM"].append(metrics_svm)

            # ── XGBoost ────────────────────────────────────────────────
            # XGBoost needs 0-indexed labels
            from sklearn.preprocessing import LabelEncoder
            from sklearn.utils.class_weight import compute_sample_weight

            le = LabelEncoder()
            le.fit(y_pool)  # fit on full pool to ensure all classes are known
            y_sub_enc = le.transform(y_sub)
            y_test_enc = le.transform(y_test)

            n_classes = len(le.classes_)
            xgb = XGBClassifier(
                max_depth=6,
                learning_rate=0.1,
                n_estimators=300,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="multi:softmax",
                num_class=n_classes,
                eval_metric="mlogloss",
                use_label_encoder=False,
                random_state=seed,
                verbosity=0,
            )
            sw = compute_sample_weight("balanced", y_sub)
            xgb.fit(X_sub_s, y_sub_enc, sample_weight=sw)
            y_pred_xgb_enc = xgb.predict(X_test_s)
            y_pred_xgb = le.inverse_transform(y_pred_xgb_enc)
            metrics_xgb = evaluate(y_test, y_pred_xgb)
            metrics_xgb["n_train"] = int(n_train)
            metrics_xgb["seed"] = seed
            emb_results[frac_key]["XGBoost"].append(metrics_xgb)

            print(
                f"  frac={frac:.2f} seed={seed:4d} n={n_train:4d}  "
                f"SVM acc={metrics_svm['accuracy']:.4f} f1m={metrics_svm['f1_macro']:.4f}  "
                f"XGB acc={metrics_xgb['accuracy']:.4f} f1m={metrics_xgb['f1_macro']:.4f}"
            )

    all_results[emb_name] = emb_results

# ── Save JSON ──────────────────────────────────────────────────────────────
with open(f"{BASE}/sample_efficiency_results.json", "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\nSaved: {BASE}/sample_efficiency_results.json")

# ── Aggregate for plotting ─────────────────────────────────────────────────
# Build summary table
rows = []
for emb_name in CONFIGS:
    for frac_key in all_results[emb_name]:
        for model in ["SVM", "XGBoost"]:
            runs = all_results[emb_name][frac_key][model]
            accs = [r["accuracy"] for r in runs]
            f1ms = [r["f1_macro"] for r in runs]
            f1ws = [r["f1_weighted"] for r in runs]
            n_train = runs[0]["n_train"]
            rows.append({
                "embedding": emb_name,
                "fraction": float(frac_key),
                "model": model,
                "n_train": n_train,
                "accuracy_mean": np.mean(accs),
                "accuracy_std": np.std(accs),
                "f1_macro_mean": np.mean(f1ms),
                "f1_macro_std": np.std(f1ms),
                "f1_weighted_mean": np.mean(f1ws),
                "f1_weighted_std": np.std(f1ws),
            })

summary = pd.DataFrame(rows)

# ── Print summary table ───────────────────────────────────────────────────
print("\n" + "="*110)
print("SAMPLE EFFICIENCY RESULTS SUMMARY")
print("="*110)
print(f"{'Embedding':<12} {'Model':<8} {'Frac':>5} {'N_train':>7}  "
      f"{'Accuracy':>16}  {'F1 Macro':>16}  {'F1 Weighted':>16}")
print("-"*110)
for _, r in summary.iterrows():
    print(f"{r['embedding']:<12} {r['model']:<8} {r['fraction']:>5.2f} {r['n_train']:>7d}  "
          f"{r['accuracy_mean']:>7.4f} +/- {r['accuracy_std']:.4f}  "
          f"{r['f1_macro_mean']:>7.4f} +/- {r['f1_macro_std']:.4f}  "
          f"{r['f1_weighted_mean']:>7.4f} +/- {r['f1_weighted_std']:.4f}")
print("="*110)


# ── Plotting helper ────────────────────────────────────────────────────────
def make_plot(metric_col, ylabel, filename):
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for emb_name, cfg in CONFIGS.items():
        color = cfg["color"]
        for model, ls, marker in [("SVM", "-", "o"), ("XGBoost", "--", "s")]:
            mask = (summary["embedding"] == emb_name) & (summary["model"] == model)
            sub = summary[mask].sort_values("fraction")
            x = sub["fraction"].values
            y_mean = sub[f"{metric_col}_mean"].values
            y_std = sub[f"{metric_col}_std"].values

            label = f"{emb_name} {model}"
            ax.plot(x, y_mean, ls, color=color, marker=marker, markersize=6,
                    linewidth=2, label=label, zorder=3)
            ax.fill_between(x, y_mean - y_std, y_mean + y_std,
                            color=color, alpha=0.15, zorder=2)

    ax.set_xlabel("Training Fraction", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(f"Sample Efficiency: {ylabel}", fontsize=14, fontweight="bold")
    ax.set_xticks(FRACTIONS)
    ax.set_xticklabels([f"{f:.0%}\n(n~{int(f*3270)})" for f in FRACTIONS], fontsize=9)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.05, 1.05)

    # Add secondary x-axis showing absolute counts (from first embedding, first model)
    fig.tight_layout()
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    print(f"Saved: {filename}")
    plt.close(fig)


make_plot("f1_macro", "F1 Macro Score", f"{BASE}/sample_efficiency_plot.png")
make_plot("accuracy", "Accuracy", f"{BASE}/sample_efficiency_accuracy_plot.png")

print("\nDone!")
