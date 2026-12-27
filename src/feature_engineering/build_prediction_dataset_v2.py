import   pandas as pd
import   numpy as np

PRICE_FILE = "clean_stock_prices.csv"
SENTIMENT_FILE = "daily_sentiment.csv"
OUTPUT_FILE = "stock_prediction_dataset_v2.csv"

tickers   = ["AAPL", "AMZN", "GOOG", "MSFT", "TSLA"]

# Load cleaned prices.
prices = pd.read_csv(PRICE_FILE)
prices["date"] = pd.to_datetime(prices["day_date"], errors="coerce")
prices = prices[prices["ticker_symbol"].isin(tickers)].copy()
prices = prices.dropna(subset=["date"])
prices = prices.sort_values(["ticker_symbol", "date"])

#   Reject duplicate ticker-date observations.
assert   not prices.duplicated(["ticker_symbol", "date"]).any()

#   Calculate market features and next-session targets.
g   = prices.groupby("ticker_symbol", sort=False)

prices["daily_return"] = g["close_value"].pct_change()
prices["intraday_return"] = (
    prices["close_value"] - prices["open_value"]
) / prices["open_value"]

prices["daily_range"] = (
    prices["high_value"] - prices["low_value"]
) / prices["close_value"]

prices["volume_change"]   = g["volume"].pct_change()

prices["next_date"] = g["date"].shift(-1)
prices["next_close"] = g["close_value"].shift(-1)
prices["next_return"] = (
    prices["next_close"] / prices["close_value"] - 1
)

#   Exclude exactly unchanged closes from the binary direction target.
prices["target_up"]   = np.where(
      prices["next_return"].notna(),
      (prices["next_return"] > 0).astype(int),
      np.nan
)

# Load and merge daily sentiment.
sentiment = pd.read_csv(SENTIMENT_FILE)
sentiment["date"] = pd.to_datetime(
    sentiment["date"], errors="coerce"
)

data   = prices.merge(
      sentiment,
      on=["ticker_symbol", "date"],
      how="left",
      validate="one_to_one"
)

#   Missing tweet counts mean no matching daily tweet record.
data["tweet_count"]   = data["tweet_count"].fillna(0)

sentiment_cols   = [
      "avg_positive",
      "avg_negative",
      "avg_neutral",
      "avg_confidence",
      "net_sentiment"
]

data["has_tweets"]   = (data["tweet_count"] > 0).astype(int)

# Lag tweet features by one retained trading session.
# Features on date t now use sentiment from the previous
# retained session, rather than the entire current calendar day.
data = data.sort_values(["ticker_symbol", "date"])
g = data.groupby("ticker_symbol", sort=False)

for   col in sentiment_cols + ["tweet_count", "has_tweets"]:
      data[col] = g[col].shift(1)

# Preserve missing sentiment separately from genuine neutral sentiment.
data["has_tweets"] = data["has_tweets"].fillna(0).astype(int)
data["tweet_count"] = data["tweet_count"].fillna(0)

data[sentiment_cols]   = data[sentiment_cols].fillna(0)

#   Restrict the experiment to the tweet study period.
data   = data[data["date"] >= "2015-01-01"].copy()

required   = [
      "next_return",
      "daily_return",
      "intraday_return",
      "daily_range",
      "volume_change"
]

data   = data.dropna(subset=required + ["target_up"])
data["target_up"]   = data["target_up"].astype(int)

data   = data.sort_values(["date", "ticker_symbol"])
data.to_csv(OUTPUT_FILE,   index=False)

print("SUCCESS!")
print("Output:", OUTPUT_FILE)
print("Rows:", len(data))
print("\nRows per ticker:")
print(data["ticker_symbol"].value_counts().sort_index())
print("\nDate range:",
      data["date"].min().date(), "to",
      data["date"].max().date())
print("\nTarget distribution:")
print(data["target_up"].value_counts().sort_index())
print("\nZero next-session returns:",
      (data["next_return"] == 0).sum())
print("\nSample:")
print(data[[
    "ticker_symbol", "date", "next_date",
    "close_value", "tweet_count", "net_sentiment",
    "next_return", "target_up"
]].head(10).to_string(index=False))
