import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

df   = pd.read_csv("stock_prediction_dataset_v2.csv")
df["date"]   = pd.to_datetime(df["date"], errors="coerce")

market   = [
      "daily_return",
      "intraday_return",
      "daily_range",
      "volume_change"
]

sentiment   = [
      "avg_positive",
      "avg_negative",
      "avg_neutral",
      "avg_confidence",
      "net_sentiment",
      "tweet_count"
]

cols   = market + sentiment + ["target_up", "has_tweets"]

for   col in cols:
      df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["date"] + cols)
df["target_up"] = df["target_up"].astype(int)

#   Use only rows with genuine lagged sentiment coverage.
df   = df[df["has_tweets"] == 1].copy()

print("PAIRED    AUC COMPARISON")
print("Market-only    vs combined Logistic Regression")

for   year in [2016, 2017, 2018, 2019]:
      train = df[df["date"].dt.year < year]
      test = df[df["date"].dt.year == year]

      if train.empty or test.empty or train["target_up"].nunique() < 2:
          continue

      y_train = train["target_up"]
      y_test = test["target_up"]

      if y_test.nunique() < 2:
          continue

      results = {}

      for name, features in [
          ("Market-only", market),
          ("Combined", market + sentiment)
      ]:
          model = Pipeline([
              ("scaler", StandardScaler()),
              ("classifier", LogisticRegression(max_iter=2000))
          ])

          model.fit(train[features], y_train)
          probabilities = model.predict_proba(test[features])[:, 1]

          results[name] = roc_auc_score(y_test, probabilities)

      difference = results["Combined"] - results["Market-only"]

      print(
          f"{year}: Market AUC={results['Market-only']:.4f} | "
          f"Combined AUC={results['Combined']:.4f} | "
          f"Difference={difference:+.4f}"
      )

print("\nPositive   difference means combined features ranked outcomes better.")
print("This   comparison alone does not establish statistical significance.")
