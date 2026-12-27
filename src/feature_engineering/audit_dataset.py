import    pandas as pd
import    numpy as np

d   = pd.read_csv("stock_prediction_dataset_v2.csv")

d["day_date"] = pd.to_datetime(d["day_date"])
d["date"] = pd.to_datetime(d["date"])
d["next_date"] = pd.to_datetime(d["next_date"])

d   = d.sort_values(["ticker_symbol", "day_date"])
g   = d.groupby("ticker_symbol")

expected_date = g["day_date"].shift(-1)
expected_close = g["close_value"].shift(-1)
calculated_return = d["next_close"] / d["close_value"] - 1

print("date    vs day_date mismatches:",
         (d["date"] != d["day_date"]).sum())

print("next_date    mismatches:",
         (d["next_date"] != expected_date).sum())

print("next_close    mismatches:",
         (~np.isclose(d["next_close"], expected_close,
                      equal_nan=True)).sum())

print("next_return    mismatches:",
         (~np.isclose(d["next_return"], calculated_return,
                      equal_nan=True)).sum())

print("target_up    mismatches:",
         (d["target_up"] != (d["next_return"] > 0).astype(int)).sum())

print("\nRows      per ticker:")
print(d["ticker_symbol"].value_counts().sort_index())

print("\nSample      rows:")
print(d[["ticker_symbol",      "day_date", "next_date",
              "close_value", "next_close", "next_return",
              "target_up"]].head(10).to_string(index=False))
