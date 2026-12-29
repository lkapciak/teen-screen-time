import pandas as pd
from sklearn.model_selection import train_test_split

print("Loading raw data from data/raw/teen_screen_time.csv ...")
raw_data = pd.read_csv("data/raw/teen_screen_time.csv")

processed_df = raw_data.copy()
processed_df = processed_df.dropna(subset=["primary_platform"])
processed_df = processed_df.drop(columns=["teen_id", "anxiety_score"]) # avoiding data leakage

train, test = train_test_split(
    processed_df,
    test_size=0.2,
    random_state=42,
    stratify=processed_df['high_anxiety']
)

print("Saving datasets to data/processed/ ...")
train.to_csv("data/processed/train.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)
print("Preprocessing done!")