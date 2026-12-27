import   pandas as pd
import   numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix
)

df   = pd.read_csv("stock_prediction_dataset_v2.csv")
df["date"]   = pd.to_datetime(df["date"])

market   = [
      "daily_return", "intraday_return",
      "daily_range", "volume_change"
]

sentiment   = [
      "avg_positive", "avg_negative", "avg_neutral",
      "avg_confidence", "net_sentiment",
      "tweet_count", "has_tweets"
]

features   = {
      "Market-only": market,
      "Sentiment-only": sentiment,
      "Combined": market + sentiment
}

for   col in market + sentiment:
      df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["date", "target_up"] + market + sentiment)
df["target_up"] = df["target_up"].astype(int)

cutoff = pd.Timestamp("2019-05-01")
train = df[df["date"] < cutoff]
test = df[df["date"] >= cutoff].copy()

print("TEST   PERIOD:", test.date.min().date(), "to", test.date.max().date())
print("Actual   up proportion:", round(test.target_up.mean(), 4))

for   name, cols in features.items():
      model = Pipeline([
          ("scaler", StandardScaler()),
          ("classifier", LogisticRegression(max_iter=2000))
      ])

      model.fit(train[cols], train["target_up"])
      test[name + "_prob"] = model.predict_proba(test[cols])[:, 1]
      test[name + "_pred"] = (test[name + "_prob"] >= 0.5).astype(int)

      print(f"\n{name}")
      print("Predicted up proportion:", round(test[name + "_pred"].mean(), 4))
      print("Accuracy:", round(accuracy_score(test.target_up, test[name + "_pred"]), 4))
      print("Balanced accuracy:", round(balanced_accuracy_score(test.target_up, test[name + "_pred"]), 4))
      print("ROC-AUC:", round(roc_auc_score(test.target_up, test[name + "_prob"]), 4))
      print("Confusion matrix:")
      print(confusion_matrix(test.target_up, test[name + "_pred"]))

print("\nMARKET-ONLY   RESULTS BY COMPANY")
for   ticker, group in test.groupby("ticker_symbol"):
      print(
          ticker,
          "| rows:", len(group),
          "| accuracy:", round(accuracy_score(group.target_up, group["Market-only_pred"]), 4),
          "| actual up:", round(group.target_up.mean(), 4),
          "| predicted up:", round(group["Market-only_pred"].mean(), 4)
      )

print("\nCOMBINED   MODEL RESULTS BY COMPANY")
for   ticker, group in test.groupby("ticker_symbol"):
      print(
          ticker,
          "| rows:", len(group),
          "| accuracy:", round(accuracy_score(group.target_up, group["Combined_pred"]), 4),
          "| actual up:", round(group.target_up.mean(), 4),
          "| predicted up:", round(group["Combined_pred"].mean(), 4)
      )
