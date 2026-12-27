import time
import pandas as pd
from transformers import pipeline

INPUT_FILE   = "five_companies_tweets.csv"
OUTPUT_FILE   = "finbert_pilot_100.csv"

print("Reading   100 real tweets...")
df   = pd.read_csv(INPUT_FILE, nrows=100)

df["body"]   = df["body"].fillna("").astype(str)

print("Loading   FinBERT...")
model   = pipeline(
      "text-classification",
      model="ProsusAI/finbert",
      top_k=None
)

print("Analysing   tweets...")
start   = time.time()

results   = model(
      df["body"].tolist(),
      batch_size=8,
      truncation=True
)

elapsed   = time.time() - start

for   label in ["positive", "negative", "neutral"]:
      df[f"sentiment_{label}"] = [
          next(item["score"] for item in scores if item["label"] == label)
          for scores in results
      ]

df["sentiment_label"] = df[
    ["sentiment_positive", "sentiment_negative", "sentiment_neutral"]
].idxmax(axis=1).str.replace("sentiment_", "", regex=False)

df.to_csv(OUTPUT_FILE,   index=False)

print("\n--- PILOT RESULTS ---")
print("Tweets processed:", len(df))
print(f"Processing time: {elapsed:.2f} seconds")
print(f"Average time per tweet: {elapsed / len(df):.3f} seconds")
print("\nSentiment counts:")
print(df["sentiment_label"].value_counts())
print("\nSample predictions:")
print(df[[
    "ticker_symbol", "body", "sentiment_label",
    "sentiment_positive", "sentiment_negative", "sentiment_neutral"
]].head(10).to_string(index=False))
print(f"\nSaved results to: {OUTPUT_FILE}")
