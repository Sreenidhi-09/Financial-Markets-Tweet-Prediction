import    pandas as pd

INPUT_FILE     = "../archive(3)/CompanyValues.csv"
OUTPUT_FILE     = "clean_stock_prices.csv"

prices    = pd.read_csv(INPUT_FILE)
prices["day_date"]    = pd.to_datetime(prices["day_date"], errors="coerce")

market_cols   = [
      "open_value", "high_value", "low_value",
      "close_value", "volume"
]

prices    = prices.dropna(subset=["day_date"])
prices    = prices.sort_values(["ticker_symbol", "day_date"]).copy()

# Flag rows whose complete market data is identical to the
# preceding row for the same ticker.
previous = prices.groupby("ticker_symbol")[market_cols].shift(1)

same_as_previous   = (
      prices[market_cols].eq(previous).all(axis=1)
)

cleaned    = prices.loc[~same_as_previous].copy()

cleaned.to_csv(OUTPUT_FILE,     index=False)

print("SUCCESS!")
print("Original rows:", len(prices))
print("Rows removed as repeated market records:", int(same_as_previous.sum()))
print("Cleaned rows:", len(cleaned))
print("\nRows per ticker:")
print(cleaned["ticker_symbol"].value_counts().sort_index())

print("\nAAPL   around New Year 2015:")
aapl   = cleaned[
      (cleaned["ticker_symbol"] == "AAPL")
      & cleaned["day_date"].between("2014-12-30", "2015-01-12")
]
print(aapl[["day_date"]    + market_cols].to_string(index=False))

print("\nOutput:",    OUTPUT_FILE)
