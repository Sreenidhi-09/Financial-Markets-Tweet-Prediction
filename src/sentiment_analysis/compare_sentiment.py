import   pandas as pd
from   vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

df   = pd.read_csv("finbert_pilot_100.csv")
analyzer   = SentimentIntensityAnalyzer()

def   vader_label(text):
      score = analyzer.polarity_scores(str(text))["compound"]
      if score >= 0.05:
          return "positive"
      elif score <= -0.05:
          return "negative"
      return "neutral"

df["vader_label"]   = df["body"].fillna("").apply(vader_label)
df["models_agree"]   = df["sentiment_label"] == df["vader_label"]

print("\n---    SENTIMENT DISTRIBUTION ---")
print("\nFinBERT:")
print(df["sentiment_label"].value_counts())

print("\nVADER:")
print(df["vader_label"].value_counts())

print("\nModel    agreement:")
print(f"{df['models_agree'].mean()    * 100:.1f}%")
print(f"{df['models_agree'].sum()}    out of {len(df)} tweets")

print("\n---   EXAMPLES WHERE MODELS DISAGREE ---")
disagreements   = df.loc[
      ~df["models_agree"],
      ["ticker_symbol", "body", "sentiment_label", "vader_label"]
]

print(disagreements.head(15).to_string(index=False))

df.to_csv("sentiment_model_comparison_100.csv",    index=False)
print("\nSaved:    sentiment_model_comparison_100.csv")
