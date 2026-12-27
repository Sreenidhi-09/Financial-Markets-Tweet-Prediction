import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score
)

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

feature_sets   = {
      "Market-only": market,
      "Sentiment-only": sentiment,
      "Combined": market + sentiment
}

for   col in market + sentiment + ["has_tweets", "target_up"]:
      df[col] = pd.to_numeric(df[col], errors="coerce")

df   = df.replace([np.inf, -np.inf], np.nan)
df   = df.dropna(
      subset=["date", "target_up", "has_tweets"] + market + sentiment
)

df["target_up"]   = df["target_up"].astype(int)
df   = df[df["has_tweets"] == 1].copy()

models   = {
      "Logistic Regression": lambda: Pipeline([
          ("scaler", StandardScaler()),
          ("classifier", LogisticRegression(max_iter=2000))
      ]),
      "Random Forest": lambda: RandomForestClassifier(
          n_estimators=300,
          min_samples_leaf=10,
          class_weight="balanced",
          random_state=42,
          n_jobs=-1
      )
}

print("MODEL COMPARISON: LOGISTIC REGRESSION vs RANDOM FOREST")
print("Chronological test years: 2018 and 2019")
print("All models use identical tweet-covered train/test rows.")

for   year in [2018, 2019]:
      train = df[df["date"].dt.year < year].copy()
      test = df[df["date"].dt.year == year].copy()

      if train.empty or test.empty or train["target_up"].nunique() < 2:
          print(f"\nSkipping {year}: insufficient data.")
          continue

      y_train = train["target_up"]
      y_test = test["target_up"]

      print("\n" + "=" * 65)
      print(f"TEST YEAR: {year}")
      print(f"Train rows: {len(train)} | Test rows: {len(test)}")
      print(f"Actual up proportion: {y_test.mean():.4f}")

      baseline = DummyClassifier(strategy="most_frequent")
      baseline.fit(np.zeros((len(train), 1)), y_train)
      baseline_pred = baseline.predict(np.zeros((len(test), 1)))

      print(
          f"Baseline | Accuracy: {accuracy_score(y_test, baseline_pred):.4f} "
          f"| Balanced accuracy: "
          f"{balanced_accuracy_score(y_test, baseline_pred):.4f}"
      )

      for feature_name, features in feature_sets.items():
          for model_name, make_model in models.items():
              model = make_model()
              model.fit(train[features], y_train)

              pred = model.predict(test[features])
              prob = model.predict_proba(test[features])[:, 1]

              print(
                  f"{feature_name:15s} | {model_name:20s} | "
                  f"Acc: {accuracy_score(y_test, pred):.4f} | "
                  f"Bal Acc: {balanced_accuracy_score(y_test, pred):.4f} | "
                  f"AUC: {roc_auc_score(y_test, prob):.4f}"
              )

print("\nComparison   complete. No existing files were changed.")
