
import   pandas as pd
import   numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

df   = pd.read_csv("stock_prediction_dataset_v2.csv")
df["date"]   = pd.to_datetime(df["date"], errors="coerce")

market   = [
      "daily_return", "intraday_return",
      "daily_range", "volume_change"
]

sentiment   = [
      "avg_positive", "avg_negative", "avg_neutral",
      "avg_confidence", "net_sentiment", "tweet_count"
]

cols   = market + sentiment + ["target_up", "has_tweets"]

for   col in cols:
      df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["date", "ticker_symbol"] + cols)
df = df[df["has_tweets"] == 1].copy()
df["target_up"] = df["target_up"].astype(int)

print("PER-COMPANY SENTIMENT EVALUATION")
print("Training: all earlier years; testing: 2019")
print("Metric: ROC-AUC")

for   ticker in sorted(df["ticker_symbol"].unique()):
      stock = df[df["ticker_symbol"] == ticker].copy()

      train = stock[stock["date"].dt.year < 2019]
      test = stock[stock["date"].dt.year == 2019]

      if train.empty or test.empty:
          continue
      if train["target_up"].nunique() < 2 or test["target_up"].nunique() < 2:
          print(f"\n{ticker}: skipped; only one target class.")
          continue

      print(f"\n{ticker} | train={len(train)} | test={len(test)}")

      for name, features in [
          ("Market-only", market),
          ("Sentiment-only", sentiment),
          ("Combined", market + sentiment),
      ]:
          model = Pipeline([
              ("scaler", StandardScaler()),
              ("classifier", LogisticRegression(max_iter=2000)),
          ])

          model.fit(train[features], train["target_up"])
          probs = model.predict_proba(test[features])[:, 1]
          auc = roc_auc_score(test["target_up"], probs)

          print(f"{name:15s} AUC={auc:.4f}")

print("\nReminder:   one test year per stock; interpret cautiously.")
