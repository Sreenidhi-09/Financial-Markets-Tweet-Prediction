
import    numpy as np
import    pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEED   = 42
N_BOOTSTRAPS      = 2000

MARKET    = [
      "daily_return",
      "intraday_return",
      "daily_range",
      "volume_change",
]

SENTIMENT   = [
      "avg_positive",
      "avg_negative",
      "avg_neutral",
      "avg_confidence",
      "net_sentiment",
      "tweet_count",
]

df   = pd.read_csv("stock_prediction_dataset_v2.csv")
df["date"]   = pd.to_datetime(df["date"], errors="coerce")

numeric_cols   = MARKET + SENTIMENT + ["target_up", "has_tweets"]
for   col in numeric_cols:
      df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["date", "ticker_symbol"] + numeric_cols)
df = df[df["has_tweets"] == 1].copy()
df["target_up"] = df["target_up"].astype(int)

rng   = np.random.default_rng(SEED)

print("DATE-BLOCK BOOTSTRAP")
print("Comparing combined AUC minus market-only AUC")
print(f"Bootstrap repetitions: {N_BOOTSTRAPS}")
print("Only rows with has_tweets = 1 are included.")

for   year in [2016, 2017, 2018, 2019]:
      train = df[df["date"].dt.year < year].copy()
      test = df[df["date"].dt.year == year].copy()

      if train.empty or test.empty:
          continue
      if train["target_up"].nunique() < 2 or test["target_up"].nunique() < 2:
          continue

      models = {}
      probabilities = {}

      for name, features in [
          ("Market-only", MARKET),
          ("Combined", MARKET + SENTIMENT),
      ]:
          model = Pipeline([
              ("scaler", StandardScaler()),
              ("classifier", LogisticRegression(max_iter=2000)),
          ])
          model.fit(train[features], train["target_up"])
          models[name] = model
          probabilities[name] = model.predict_proba(test[features])[:, 1]

      test = test.reset_index(drop=True)
      test["p_market"] = probabilities["Market-only"]
      test["p_combined"] = probabilities["Combined"]

      observed_market = roc_auc_score(
          test["target_up"], test["p_market"]
      )
      observed_combined = roc_auc_score(
          test["target_up"], test["p_combined"]
      )
      observed_diff = observed_combined - observed_market

      # Each date is a block containing all available companies.
      date_groups = {
          date: group.index.to_numpy()
          for date, group in test.groupby("date")
      }
      dates = list(date_groups.keys())

      bootstrap_diffs = []

      for _ in range(N_BOOTSTRAPS):
          sampled_dates = rng.choice(
              dates, size=len(dates), replace=True
          )
          sampled_indices = np.concatenate([
              date_groups[date] for date in sampled_dates
          ])
          sample = test.iloc[sampled_indices]

          if sample["target_up"].nunique() < 2:
              continue

          auc_market = roc_auc_score(
              sample["target_up"], sample["p_market"]
          )
          auc_combined = roc_auc_score(
              sample["target_up"], sample["p_combined"]
          )
          bootstrap_diffs.append(auc_combined - auc_market)

      if len(bootstrap_diffs) < 100:
          print(f"\n{year}: Not enough valid bootstrap samples.")
          continue

      lower, upper = np.percentile(bootstrap_diffs, [2.5, 97.5])

      print(f"\nYear: {year}")
      print(f"Test dates: {len(dates)}")
      print(f"Market-only AUC: {observed_market:.4f}")
      print(f"Combined AUC:    {observed_combined:.4f}")
      print(f"Observed difference: {observed_diff:+.4f}")
      print(f"95% bootstrap CI: [{lower:+.4f}, {upper:+.4f}]")
      print(f"Valid bootstrap samples: {len(bootstrap_diffs)}")

      if lower > 0:
          print("Interpretation: CI is entirely positive.")
      elif upper < 0:
          print("Interpretation: CI is entirely negative.")
      else:
          print("Interpretation: CI includes zero; direction is uncertain.")

print("\nNote:   Models are fitted once per year; bootstrap resamples")
print("test   dates only. This does not capture training uncertainty.")

import   pandas as pd

df   = pd.read_csv("stock_prediction_dataset_v2.csv")

print("Columns   in dataset:")
print(df.columns.tolist())

print("\nFirst    five rows:")
print(df[["date",    "ticker_symbol"]].head())

print("\nRows per year:")
df["date"] = pd.to_datetime(df["date"], errors="coerce")
print(df.groupby(df["date"].dt.year).size())
