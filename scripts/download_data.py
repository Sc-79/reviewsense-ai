from pathlib import Path

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading IMDb dataset from Hugging Face...")

    dataset = load_dataset("stanfordnlp/imdb")

    print("\nExporting training dataset...")
    train_df = dataset["train"].to_pandas()
    train_df.to_csv(DATA_DIR / "imdb_train.csv", index=False)

    print("Exporting testing dataset...")
    test_df = dataset["test"].to_pandas()
    test_df.to_csv(DATA_DIR / "imdb_test.csv", index=False)

    print("\nDataset download completed!")
    print(f"Training rows: {len(train_df)}")
    print(f"Testing rows: {len(test_df)}")

    print("\nTraining label distribution:")
    print(train_df["label"].value_counts().sort_index())

    print("\nTesting label distribution:")
    print(test_df["label"].value_counts().sort_index())

    print("\nSaved files:")
    print(DATA_DIR / "imdb_train.csv")
    print(DATA_DIR / "imdb_test.csv")


if __name__ == "__main__":
    main()
