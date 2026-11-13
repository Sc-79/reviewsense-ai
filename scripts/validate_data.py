from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def inspect_dataset(name, df):
    print(f"\n{'=' * 50}")
    print(f"{name} DATASET")
    print(f"{'=' * 50}")

    print("Shape:", df.shape)
    print("Missing values:")
    print(df.isnull().sum())

    print("\nDuplicate reviews:", df["text"].duplicated().sum())
    print("Empty reviews:", df["text"].fillna("").str.strip().eq("").sum())

    print("\nLabel distribution:")
    print(df["label"].value_counts(dropna=False).sort_index())

    print("\nReview length statistics:")
    lengths = df["text"].fillna("").astype(str).str.split().str.len()
    print(lengths.describe())


def clean_dataset(df):
    cleaned = df.dropna(subset=["text", "label"]).copy()
    cleaned["text"] = cleaned["text"].astype(str).str.strip()
    cleaned = cleaned[cleaned["text"] != ""]
    cleaned = cleaned[cleaned["label"].isin([0, 1])]
    cleaned["label"] = cleaned["label"].astype(int)
    cleaned = cleaned.drop_duplicates(subset=["text"])
    return cleaned.reset_index(drop=True)


def main():
    train_path = DATA_DIR / "imdb_train.csv"
    test_path = DATA_DIR / "imdb_test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Dataset files not found. Run scripts/download_data.py first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    required_columns = {"text", "label"}
    for name, df in [("TRAIN", train_df), ("TEST", test_df)]:
        if not required_columns.issubset(df.columns):
            raise ValueError(f"{name} dataset must contain text and label columns.")

    inspect_dataset("TRAIN", train_df)
    inspect_dataset("TEST", test_df)

    train_clean = clean_dataset(train_df)
    test_clean = clean_dataset(test_df)

    train_texts = set(train_clean["text"])
    overlap = test_clean["text"].isin(train_texts).sum()

    print("\n" + "=" * 50)
    print("CLEANING SUMMARY")
    print("=" * 50)
    print(f"Training rows before: {len(train_df)}")
    print(f"Training rows after:  {len(train_clean)}")
    print(f"Testing rows before:  {len(test_df)}")
    print(f"Testing rows after:   {len(test_clean)}")
    print(f"Exact text overlap between train and test: {overlap}")

    if overlap:
        print("WARNING: Removing test rows whose text also appears in training data.")
        test_clean = test_clean[~test_clean["text"].isin(train_texts)].reset_index(
            drop=True
        )

    train_clean.to_csv(DATA_DIR / "imdb_train_clean.csv", index=False)
    test_clean.to_csv(DATA_DIR / "imdb_test_clean.csv", index=False)

    print("\nCleaned datasets saved successfully.")
    print("Training:", train_clean.shape)
    print("Testing:", test_clean.shape)


if __name__ == "__main__":
    main()
