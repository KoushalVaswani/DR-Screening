import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

RAW = Path("data/raw")

df = pd.read_csv(RAW / "train.csv")

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["diagnosis"],
    random_state=42,
)

train_df.to_csv(RAW / "train_split.csv", index=False)
val_df.to_csv(RAW / "val_split.csv", index=False)

print("Train:", len(train_df), "| Val:", len(val_df))
print("\nTrain class counts:")
print(train_df["diagnosis"].value_counts().sort_index())
print("\nVal class counts:")
print(val_df["diagnosis"].value_counts().sort_index())

# Sanity checks
assert len(train_df) + len(val_df) == len(df)
assert set(train_df["id_code"]).isdisjoint(set(val_df["id_code"])), "Overlap between train and val!"
print("\nOK: no overlap, all images accounted for")