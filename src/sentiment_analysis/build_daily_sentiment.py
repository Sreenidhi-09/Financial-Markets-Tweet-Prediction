import pandas as pd
import os

INPUT_FILE = "five_companies_tweets_finbert.csv"
OUTPUT_FILE = "daily_sentiment.csv"
CHUNK_SIZE = 100_000

columns   = [
      "ticker_symbol",
      "date",
      "finbert_positive",
      "finbert_negative",
      "finbert_neutral",
      "finbert_confidence",
]

#   Accumulate daily totals across chunks.
daily_parts   = []

print("Reading    FinBERT results in chunks...")

for   chunk_number, chunk in enumerate(
      pd.read_csv(INPUT_FILE, usecols=columns, chunksize=CHUNK_SIZE),
      start=1
):
      chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
      chunk = chunk.dropna(subset=["date", "ticker_symbol"])

      grouped = chunk.groupby(["ticker_symbol", "date"]).agg(
          tweet_count=("finbert_positive", "size"),
          positive_sum=("finbert_positive", "sum"),
          negative_sum=("finbert_negative", "sum"),
          neutral_sum=("finbert_neutral", "sum"),
          confidence_sum=("finbert_confidence", "sum"),
      ).reset_index()

      daily_parts.append(grouped)

      if chunk_number % 10 == 0:
          print(f"Processed {chunk_number} chunks...")

print("Combining   daily totals...")

daily    = pd.concat(daily_parts, ignore_index=True)

daily   = daily.groupby(["ticker_symbol", "date"], as_index=False).agg(
      tweet_count=("tweet_count", "sum"),
      positive_sum=("positive_sum", "sum"),
      negative_sum=("negative_sum", "sum"),
      neutral_sum=("neutral_sum", "sum"),
      confidence_sum=("confidence_sum", "sum"),
)

daily["avg_positive"] = daily["positive_sum"] / daily["tweet_count"]
daily["avg_negative"] = daily["negative_sum"] / daily["tweet_count"]
daily["avg_neutral"] = daily["neutral_sum"] / daily["tweet_count"]
daily["avg_confidence"] = daily["confidence_sum"] / daily["tweet_count"]
daily["net_sentiment"] = daily["avg_positive"] - daily["avg_negative"]

daily   = daily.drop(columns=[
      "positive_sum", "negative_sum", "neutral_sum", "confidence_sum"
])

daily["date"]    = daily["date"].dt.strftime("%Y-%m-%d")
daily    = daily.sort_values(["ticker_symbol", "date"])

daily.to_csv(OUTPUT_FILE,   index=False)

print("\nSUCCESS!")
print(f"Output: {OUTPUT_FILE}")
print(f"Daily company-date rows: {len(daily):,}")
print("\nRows per ticker:")
print(daily.groupby("ticker_symbol")["date"].count())
print("\nSample:")
print(daily.head(10).to_string(index=False))
