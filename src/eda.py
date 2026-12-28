"""Quick exploratory charts, saved to the reports/ folder."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import NUMERIC_FEATURES, TARGET, load_data

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def main():
    REPORTS.mkdir(exist_ok=True)
    df = load_data()

    print(df.describe().round(2))

    # 1. How many fire vs not-fire days
    counts = df[TARGET].map({1: "fire", 0: "no fire"}).value_counts()
    counts.plot(kind="bar", color=["#d9534f", "#5cb85c"], title="Fire vs no fire days")
    plt.ylabel("Number of days")
    plt.tight_layout()
    plt.savefig(REPORTS / "class_balance.png")
    plt.close()

    # 2. Each weather feature split by fire / not fire
    fig, axes = plt.subplots(2, 5, figsize=(16, 6))
    for ax, col in zip(axes.ravel(), NUMERIC_FEATURES):
        df.boxplot(column=col, by=TARGET, ax=ax)
        ax.set_title(col)
        ax.set_xlabel("0 = no fire, 1 = fire")
    fig.suptitle("Weather features by outcome")
    plt.tight_layout()
    plt.savefig(REPORTS / "features_by_class.png")
    plt.close()

    # 3. Correlation heatmap
    corr = df[NUMERIC_FEATURES + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im)
    ax.set_title("Correlation between features")
    plt.tight_layout()
    plt.savefig(REPORTS / "correlation.png")
    plt.close()

    # 4. Where are our samples? (world map of fire / no-fire places)
    fig, ax = plt.subplots(figsize=(12, 6))
    for value, color, label in [(0, "#5cb85c", "no fire"), (1, "#d9534f", "fire")]:
        part = df[df[TARGET] == value]
        ax.scatter(part["Longitude"], part["Latitude"], s=6, c=color, label=label, alpha=0.6)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Sample locations around the world (2023)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(REPORTS / "world_map.png")
    plt.close()

    # 5. Fire rate by climate zone
    df.groupby("ClimateZone")[TARGET].mean().sort_values().plot(kind="barh", color="#f0ad4e")
    plt.xlabel("Share of days with fire")
    plt.title("Fire rate by climate zone")
    plt.tight_layout()
    plt.savefig(REPORTS / "fire_rate_by_zone.png")
    plt.close()

    # 6. Samples per month, because the month is one of the model's features
    per_month = df.groupby(["Month", TARGET]).size().unstack(fill_value=0)
    per_month.columns = ["no fire", "fire"]
    per_month.plot(kind="bar", color=["#5cb85c", "#d9534f"], title="Samples per month (2023)")
    plt.ylabel("Number of samples")
    plt.xticks(rotation=0)
    plt.ylim(0, 125)   # leaves room for the legend
    plt.tight_layout()
    plt.savefig(REPORTS / "samples_per_month.png")
    plt.close()

    print(f"Charts saved in {REPORTS}")


if __name__ == "__main__":
    main()
