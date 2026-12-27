import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

FILE   = "stock_prediction_dataset_v2.csv"

df   = pd.read_csv(FILE)
df["date"]   = pd.to_datetime(df["date"], errors="coerce")

market_features   = [
      "daily_return",
      "intraday_return",
      "daily_range",
      "volume_change"
]

sentiment_features   = [
      "avg_positive",
      "avg_negative",
      "avg_neutral",
      "avg_confidence",
      "net_sentiment",
      "tweet_count",
      "has_tweets"
]

all_features     = market_features + sentiment_features

# Check that the required columns exist.
required = ["date", "ticker_symbol", "target_up"] + all_features
missing = [c for c in required if c not in df.columns]

if   missing:
      raise ValueError(f"Missing required columns: {missing}")

#   Ensure features are numeric and finite.
for   col in all_features:
      df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["date", "target_up"] + all_features)
df["target_up"] = df["target_up"].astype(int)

# Split chronologically by DATE, not randomly by row.
# All companies on a particular date belong to the same split.
dates = np.sort(df["date"].unique())
split_index = int(len(dates) * 0.80)
cutoff = pd.Timestamp(dates[split_index])

train   = df[df["date"] < cutoff].copy()
test   = df[df["date"] >= cutoff].copy()

print("DATASET")
print("Usable rows:", len(df))
print("Unique dates:", len(dates))
print("Training rows:", len(train))
print("Testing rows:", len(test))
print("Training period:",
      train["date"].min().date(), "to",
      train["date"].max().date())
print("Testing period:",
      test["date"].min().date(), "to",
      test["date"].max().date())

X_train   = {}
X_test   = {}

feature_sets   = {
      "Market-only": market_features,
      "Sentiment-only": sentiment_features,
      "Combined": all_features
}

y_train   = train["target_up"]
y_test   = test["target_up"]

#   Majority-class baseline learned from training data.
baseline   = DummyClassifier(strategy="most_frequent")
baseline.fit(np.zeros((len(train),    1)), y_train)
baseline_pred    = baseline.predict(np.zeros((len(test), 1)))

def   report(name, y_true, pred, probabilities=None):
      print(f"\n{name}")
      print("-" * 45)
      print(f"Accuracy:          {accuracy_score(y_true, pred):.4f}")
      print(f"Balanced accuracy: {balanced_accuracy_score(y_true, pred):.4f}")
      print(f"Precision:         {precision_score(y_true, pred, zero_division=0):.4f}")
      print(f"Recall:            {recall_score(y_true, pred, zero_division=0):.4f}")
      print(f"F1 score:          {f1_score(y_true, pred, zero_division=0):.4f}")

      if probabilities is not None and len(set(y_true)) == 2:
          print(f"ROC-AUC:           {roc_auc_score(y_true, probabilities):.4f}")

      print("Confusion matrix:")
      print(confusion_matrix(y_true, pred))

report("MAJORITY-CLASS   BASELINE", y_test, baseline_pred)

for   name, features in feature_sets.items():
      model = Pipeline([
          ("scaler", StandardScaler()),
          ("classifier", LogisticRegression(max_iter=2000))
      ])

      model.fit(train[features], y_train)

      predictions = model.predict(test[features])
      probabilities = model.predict_proba(test[features])[:, 1]

      report(name, y_test, predictions, probabilities)

print("\nDone.    All models used the same chronological test period.")
