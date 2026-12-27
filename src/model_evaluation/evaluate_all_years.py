import    pandas as pd
import    numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

df   = pd.read_csv("stock_prediction_dataset_v2.csv")
df["date"]   = pd.to_datetime(df["date"], errors="coerce")

market   = ["daily_return", "intraday_return", "daily_range", "volume_change"]
sentiment   = [
      "avg_positive", "avg_negative", "avg_neutral",
      "avg_confidence", "net_sentiment", "tweet_count"
]

feature_sets   = {
      "Market-only": market,
      "Sentiment-only": sentiment,
      "Combined": market + sentiment
}

for   col in market + sentiment + ["has_tweets", "target_up"]:
      df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["date", "target_up", "has_tweets"] + market + sentiment)
df["target_up"] = df["target_up"].astype(int)
df = df[df["has_tweets"] == 1].copy()

def   make_models():
      return {
          "Logistic": Pipeline([
              ("scaler", StandardScaler()),
              ("classifier", LogisticRegression(max_iter=2000))
          ]),
          "RandomForest": RandomForestClassifier(
              n_estimators=300,
              min_samples_leaf=10,
              class_weight="balanced",
              random_state=42,
              n_jobs=-1
          )
      }

print("CHRONOLOGICAL    EVALUATION: 2016-2019")
print("Only    rows with previous-session tweet coverage are included.")

for   year in [2016, 2017, 2018, 2019]:
      train = df[df["date"].dt.year < year].copy()
      test = df[df["date"].dt.year == year].copy()

      if train.empty or test.empty or train["target_up"].nunique() < 2:
          print(f"\nSkipping {year}: insufficient training/test data.")
          continue

      y_train = train["target_up"]
      y_test = test["target_up"]

      print("\n" + "=" * 70)
      print(f"TEST YEAR: {year}")
      print(f"Train rows: {len(train)} | Test rows: {len(test)}")
      print(f"Actual up proportion: {y_test.mean():.4f}")

      baseline = DummyClassifier(strategy="most_frequent")
      baseline.fit(np.zeros((len(train), 1)), y_train)
      base_pred = baseline.predict(np.zeros((len(test), 1)))

      print(
          f"Baseline | Acc: {accuracy_score(y_test, base_pred):.4f} "
          f"| Balanced Acc: {balanced_accuracy_score(y_test, base_pred):.4f}"
      )

      for feature_name, features in feature_sets.items():
          for model_name, model in make_models().items():
              model.fit(train[features], y_train)
              pred = model.predict(test[features])
              prob = model.predict_proba(test[features])[:, 1]

              print(
                  f"{feature_name:15s} | {model_name:12s} | "
                  f"Acc: {accuracy_score(y_test, pred):.4f} | "
                  f"Balanced Acc: {balanced_accuracy_score(y_test, pred):.4f} | "
                  f"AUC: {roc_auc_score(y_test, prob):.4f}"
              )

print("\nEvaluation     complete.")
