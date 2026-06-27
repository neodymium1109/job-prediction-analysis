"""
Step 3: Exploratory Data Analysis
Generates plots and prints key insights about the dataset.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIGURES_DIR = os.path.join(BASE_DIR, "reports", "figures")
INPUT_PATH = os.path.join(DATA_DIR, "cleaned_data.csv")
TARGET_COL = "placement_status"

sns.set_theme(style="whitegrid")
PALETTE = ["#4C72B0", "#DD8452"]


def save_fig(name):
    path = os.path.join(FIGURES_DIR, name)
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_target_distribution(df):
    """Bar plot of target class distribution."""
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[TARGET_COL].value_counts().sort_index()
    labels = {0: "Rejected (0)", 1: "Accepted (1)"}
    bars = ax.bar([labels.get(i, str(i)) for i in counts.index], counts.values,
                  color=PALETTE, edgecolor="white", linewidth=0.8)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 100,
                f"{val:,}\n({val/len(df)*100:.1f}%)", ha="center", va="bottom", fontsize=10)
    ax.set_title("Job Offer Acceptance Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Outcome")
    ax.set_ylabel("Count")
    ax.set_ylim(0, counts.max() * 1.2)
    save_fig("01_target_distribution.png")


def plot_correlation_heatmap(df):
    """Correlation heatmap for numerical features."""
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        print("  Skipping heatmap: fewer than 2 numerical columns.")
        return
    corr = num_df.corr()
    size = max(8, len(corr.columns) * 0.6)
    fig, ax = plt.subplots(figsize=(size, size * 0.8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax, annot_kws={"size": 7})
    ax.set_title("Correlation Heatmap", fontsize=14, fontweight="bold")
    save_fig("02_correlation_heatmap.png")


def plot_feature_distributions(df):
    """Histogram distributions for numerical features."""
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != TARGET_COL]
    if not num_cols:
        print("  No numerical feature columns to plot.")
        return
    ncols = 3
    nrows = (len(num_cols) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).flatten()
    for i, col in enumerate(num_cols):
        ax = axes[i]
        for val, color, label in zip([0, 1], PALETTE, ["Rejected", "Accepted"]):
            subset = df[df[TARGET_COL] == val][col].dropna()
            ax.hist(subset, bins=30, alpha=0.6, color=color, label=label, edgecolor="none")
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Feature Distributions by Acceptance Status", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig("03_feature_distributions.png")


def plot_acceptance_by_categorical(df):
    """Acceptance rate by categorical features."""
    cat_cols = [c for c in df.select_dtypes(include=["object"]).columns if c != TARGET_COL]
    if not cat_cols:
        print("  No categorical feature columns to plot.")
        return
    # Limit to columns with reasonable cardinality
    cat_cols = [c for c in cat_cols if df[c].nunique() <= 20]
    if not cat_cols:
        print("  No categorical columns with <= 20 unique values.")
        return

    ncols = 2
    nrows = (len(cat_cols) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols, 5 * nrows))
    axes = np.array(axes).flatten()

    for i, col in enumerate(cat_cols):
        ax = axes[i]
        rates = df.groupby(col)[TARGET_COL].mean().sort_values(ascending=False)
        bars = ax.bar(range(len(rates)), rates.values, color=PALETTE[0], edgecolor="white")
        ax.set_xticks(range(len(rates)))
        ax.set_xticklabels(rates.index, rotation=30, ha="right", fontsize=9)
        ax.set_title(f"Acceptance Rate by {col}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Acceptance Rate")
        ax.set_ylim(0, 1.1)
        for bar, val in zip(bars, rates.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Job Acceptance Rate by Categorical Features", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig("04_acceptance_by_category.png")


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    if not os.path.exists(INPUT_PATH):
        print(f"Input file not found: {INPUT_PATH}")
        print("Please run 02_data_cleaning.py first.")
        sys.exit(1)

    print(f"Loading cleaned data from {INPUT_PATH}...")
    df = pd.read_csv(INPUT_PATH)
    print(f"Shape: {df.shape}")

    print("\nGenerating plots...")
    plot_target_distribution(df)
    plot_correlation_heatmap(df)
    plot_feature_distributions(df)
    plot_acceptance_by_categorical(df)

    # Key insights
    print("\n--- KEY INSIGHTS ---")
    acceptance_rate = df[TARGET_COL].mean()
    print(f"Overall acceptance rate: {acceptance_rate:.2%}")
    print(f"Total records: {len(df):,}")
    print(f"Accepted: {df[TARGET_COL].sum():,} | Rejected: {(df[TARGET_COL]==0).sum():,}")

    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != TARGET_COL]
    if num_cols:
        corr_with_target = df[num_cols + [TARGET_COL]].corr()[TARGET_COL].drop(TARGET_COL)
        top_features = corr_with_target.abs().sort_values(ascending=False).head(5)
        print(f"\nTop 5 features correlated with acceptance:")
        for feat, corr_val in top_features.items():
            print(f"  {feat}: {corr_with_target[feat]:.4f}")

    print(f"\nAll figures saved to: {FIGURES_DIR}")
    return df


if __name__ == "__main__":
    main()
