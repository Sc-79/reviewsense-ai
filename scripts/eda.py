from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def main():
    train_df = pd.read_csv(DATA_DIR / "imdb_train_clean.csv")
    test_df = pd.read_csv(DATA_DIR / "imdb_test_clean.csv")

    print("=" * 50)
    print("REVIEWSENSE AI - EXPLORATORY DATA ANALYSIS")
    print("=" * 50)

    print("\nTraining dataset shape:", train_df.shape)
    print("Testing dataset shape:", test_df.shape)

    # Calculate review lengths
    train_df["review_length"] = train_df["text"].str.split().str.len()
    test_df["review_length"] = test_df["text"].str.split().str.len()

    print("\nTraining review statistics:")
    print(train_df["review_length"].describe())

    print("\nTesting review statistics:")
    print(test_df["review_length"].describe())

    # Label distribution
    print("\nTraining label distribution:")
    print(train_df["label"].value_counts().sort_index())

    sns.set_theme(style="whitegrid")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Chart 1: Sentiment distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=train_df, x="label")
    plt.title("Training Dataset - Sentiment Distribution")
    plt.xlabel("Sentiment (0 = Negative, 1 = Positive)")
    plt.ylabel("Number of Reviews")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "sentiment_distribution.png", dpi=150)
    plt.close()

    # Chart 2: Review length distribution
    plt.figure(figsize=(9, 5))
    sns.histplot(
        data=train_df,
        x="review_length",
        hue="label",
        bins=50,
        element="step",
        stat="count",
        common_norm=False,
    )
    plt.title("Review Length Distribution")
    plt.xlabel("Number of Words")
    plt.ylabel("Number of Reviews")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "review_length_distribution.png", dpi=150)
    plt.close()

    # Chart 3: Review length comparison
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=train_df, x="label", y="review_length")
    plt.title("Review Length by Sentiment")
    plt.xlabel("Sentiment (0 = Negative, 1 = Positive)")
    plt.ylabel("Number of Words")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "review_length_by_sentiment.png", dpi=150)
    plt.close()

    print("\nEDA completed successfully!")
    print("Charts saved in:", FIGURES_DIR)


if __name__ == "__main__":
    main()
