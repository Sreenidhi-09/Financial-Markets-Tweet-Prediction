import pandas as pd
from pathlib import Path

FILE   = Path("sentiment_manual_review.csv")

df   = pd.read_csv(FILE, keep_default_na=False)

if   "human_label" not in df.columns:
      df["human_label"] = ""

if   "notes" not in df.columns:
      df["notes"] = ""

valid_labels   = {
      "p": "positive",
      "n": "negative",
      "t": "neutral",
      "u": "unclear",
}

print("\nFINANCIAL TWEET MANUAL LABELLING")
print("p = positive | n = negative | t = neutral")
print("u = unclear   | s = skip | q = save and quit")

for   i in range(len(df)):
      existing = str(df.at[i, "human_label"]).strip().lower()

      if existing in {"positive", "negative", "neutral", "unclear"}:
          continue

      print("\n" + "=" * 80)
      print(f"Tweet {i + 1}/{len(df)}")
      print("Company:", df.at[i, "ticker_symbol"])
      print("Date:", df.at[i, "date"])
      print("Tweet:", str(df.at[i, "body"])[:1500])
      print("\nFinBERT:", df.at[i, "sentiment_label"])
      print("VADER:", df.at[i, "vader_label"])

      print("\nChoose: p / n / t / u / s / q")
      choice = input("Your label: ").strip().lower()

      if choice == "q":
          df.to_csv(FILE, index=False)
          print("\nProgress saved. You can resume later.")
          break

      if choice == "s":
          continue

      if choice not in valid_labels:
          print("Invalid choice. This tweet will remain unlabeled.")
          continue

      df.at[i, "human_label"] = valid_labels[choice]
      note = input("Optional note (press Enter to skip): ").strip()
      df.at[i, "notes"] = note

      # Save after every labelled tweet
      df.to_csv(FILE, index=False)
      print("Saved!")

else:
      print("\nAll tweets have been reviewed or skipped.")

df.to_csv(FILE,    index=False)

labelled = df["human_label"].astype(str).str.strip().ne("").sum()
print(f"\nProgress: {labelled}/{len(df)} tweets labelled.")
print("File:", FILE.resolve())
