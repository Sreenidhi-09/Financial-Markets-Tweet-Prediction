from   transformers import pipeline

model_name    = "ProsusAI/finbert"

print("Loading    FinBERT... The first run may download the model.")

sentiment_model    = pipeline(
       "text-classification",
       model=model_name,
       tokenizer=model_name,
       top_k=None
)

tweets    = [
       "Apple reported record quarterly revenue and strong iPhone sales.",
       "Tesla shares plunged after disappointing earnings.",
       "Microsoft stock remained unchanged during today's trading session.",
       "Amazon is expected to benefit from strong cloud computing demand.",
       "Investors are worried about Google's declining advertising revenue."
]

results    = sentiment_model(tweets, batch_size=5, truncation=True)

for    tweet, scores in zip(tweets, results):
       print("\nTweet:", tweet)
       for score in scores:
           print(f" {score['label']}: {score['score']:.4f}")
