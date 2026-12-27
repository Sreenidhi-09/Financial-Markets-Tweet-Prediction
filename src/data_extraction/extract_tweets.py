import   pandas as pd

#   Companies we want
companies   = ["AAPL", "AMZN", "TSLA", "GOOG", "MSFT"]

# --------------------------------------------------
# STEP 1: Get tweet_id + ticker for our companies
# --------------------------------------------------

print("Reading    Company_Tweet.csv...")

company_tweets   = pd.read_csv(
      "Company_Tweet.csv",
      usecols=["tweet_id", "ticker_symbol"]
)

company_tweets   = company_tweets[
      company_tweets["ticker_symbol"].isin(companies)
]

print("Relevant    company-tweet rows:", len(company_tweets))


# --------------------------------------------------
# STEP 2: Read Tweet.csv in chunks
# --------------------------------------------------

print("Reading    Tweet.csv in chunks...")

chunks   = []

for   chunk in pd.read_csv(
      "Tweet.csv",
      usecols=[
          "tweet_id",
          "post_date",
          "body",
          "comment_num",
          "retweet_num",
          "like_num"
      ],
      chunksize=100000
):

      # Keep only tweets belonging to our companies
      filtered = chunk[
          chunk["tweet_id"].isin(company_tweets["tweet_id"])
      ]

      if len(filtered) > 0:
          chunks.append(filtered)

      print("Processed chunk...")


#   Combine matching tweets
tweets   = pd.concat(chunks, ignore_index=True)

print("Matching    tweets found:", len(tweets))


# --------------------------------------------------
# STEP 3: Merge with company information
# --------------------------------------------------

print("Merging...")

final   = tweets.merge(
      company_tweets,
      on="tweet_id",
      how="inner"
)


# --------------------------------------------------
# STEP 4: Convert timestamp
# --------------------------------------------------

final["date"]   = pd.to_datetime(
      final["post_date"],
      unit="s"
)

#   Keep only the date
final["date"]   = final["date"].dt.date


# --------------------------------------------------
# STEP 5: Arrange columns
# --------------------------------------------------

final     = final[
      [
           "tweet_id",
           "ticker_symbol",
           "date",
           "body",
           "comment_num",
           "retweet_num",
           "like_num"
      ]
]


# --------------------------------------------------
# STEP 6: Save
# --------------------------------------------------

final.to_csv(
      "five_companies_tweets.csv",
      index=False
)

print("\nDONE!")
print("Saved as: five_companies_tweets.csv")
print("Total rows:", len(final))
print("\nTweets by company:")
print(final["ticker_symbol"].value_counts())
