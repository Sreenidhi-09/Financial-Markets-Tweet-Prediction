import pandas as pd
import numpy as np

PRICE_FILE = "../archive(3)/CompanyValues.csv"
SENTIMENT_FILE = "daily_sentiment.csv"
OUTPUT_FILE = "stock_prediction_dataset.csv"

# Load stock prices.
prices = pd.read_csv(PRICE_FILE)
prices["date"] = pd.to_datetime(prices["day_date"], errors="coerce")

# Keep only the five companies represented in our tweet dataset.
tickers = ["AAPL", "AMZN", "GOOG", "MSFT", "TSLA"]
prices = prices[prices["ticker_symbol"].isin(tickers)].copy()

# Sort chronologically within each ticker.
prices = prices.sort_values(["ticker_symbol", "date"])
g = prices.groupby("ticker_symbol", group_keys=False)

# Market information available by the end of date t.
prices["daily_return"] = g["close_value"].pct_change()
prices["intraday_return"] = (
    prices["close_value"] - prices["open_value"]
) / prices["open_value"]
prices["daily_range"] = (
    prices["high_value"] - prices["low_value"]
) / prices["close_value"]
prices["volume_change"] = g["volume"].pct_change()

#   Target: next available trading day's direction.
prices["next_close"]   = g["close_value"].shift(-1)
prices["next_return"]     = prices["next_close"] / prices["close_value"] - 1
prices["target_up"]     = (prices["next_return"] > 0).astype("Int64")

# Load daily tweet sentiment.
sentiment = pd.read_csv(SENTIMENT_FILE)
sentiment["date"] = pd.to_datetime(sentiment["date"], errors="coerce")

# Exact ticker/date match. Weekend tweets won't be silently shifted
# into the next trading session.
data = prices.merge(
    sentiment,
    on=["ticker_symbol", "date"],
    how="left",
    validate="one_to_one"
)

#   No tweets on a trading date means zero observed tweet volume.
data["tweet_count"]   = data["tweet_count"].fillna(0)

# Keep missing sentiment distinct from neutral sentiment.
# If no tweets were posted that day, use 0 for sentiment features
# and add an indicator so the model can distinguish that case.
sentiment_cols = [
    "avg_positive", "avg_negative", "avg_neutral",
    "avg_confidence", "net_sentiment"
]
data["has_tweets"] = (data["tweet_count"] > 0).astype(int)
data[sentiment_cols] = data[sentiment_cols].fillna(0)

#   Restrict to the period covered by the tweet dataset.
data   = data[data["date"] >= pd.Timestamp("2015-01-01")].copy()

# Drop rows without a next-day target or essential price values.
data = data.dropna(subset=[
    "next_return", "daily_return", "intraday_return",
    "daily_range", "volume_change"
])

data   = data.sort_values(["date", "ticker_symbol"])

data.to_csv(OUTPUT_FILE,     index=False)

print("SUCCESS!")
print("Output:", OUTPUT_FILE)
print("Rows:", len(data))
print("Tickers:")
print(data["ticker_symbol"].value_counts().sort_index())
print("\nDate range:", data["date"].min().date(), "to",
      data["date"].max().date())
print("\nTarget distribution:")
print(data["target_up"].value_counts(dropna=False))
print("\nSample:")
print(data[[
    "ticker_symbol", "date", "close_value", "tweet_count",
    "net_sentiment", "next_return", "target_up"
]].head(10).to_string(index=False))
