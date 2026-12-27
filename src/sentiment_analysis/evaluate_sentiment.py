
import   pandas as pd
from   sklearn.metrics import (
      accuracy_score,
      classification_report,
      confusion_matrix
)

df   = pd.read_csv("sentiment_manual_review.csv")

#   Keep only tweets with completed human labels.
df["human_label"]   = df["human_label"].astype(str).str.strip().str.lower()

print("Total tweets:", len(df))
print("Human labels:")
print(df["human_label"].value_counts())

#   Exclude unclear tweets from the initial model evaluation.
valid   = df[df["human_label"].isin(["positive", "negative", "neutral"])].copy()

labels   = ["negative", "neutral", "positive"]

for   model in ["sentiment_label", "vader_label"]:
      print("\n" + "=" * 55)
      print("MODEL:", model)

      y_true = valid["human_label"]
      y_pred = valid[model].astype(str).str.lower()

      print("Evaluated tweets:", len(valid))
      print("Accuracy:", round(accuracy_score(y_true, y_pred), 3))

      print("\nClassification report:")
      print(classification_report(
          y_true, y_pred,
          labels=labels,
          zero_division=0
      ))

      print("Confusion matrix (rows = human, columns = model):")
      print(confusion_matrix(y_true, y_pred, labels=labels))
