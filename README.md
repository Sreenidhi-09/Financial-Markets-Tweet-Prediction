# Financial Markets Tweet Prediction

A research project investigating whether aggregated financial-tweet sentiment improves next-session stock-direction prediction when added to market-derived features.

## Research question

Does daily sentiment from financial tweets improve prediction of whether a stock's next retained trading session closes up or down, compared with market features alone?

## Scope and data

- **Stocks:** AAPL, AMZN, GOOG, MSFT, TSLA
- **Tweets:** 4,008,876 extracted tweets
- **Price data:** 17,528 original observations; 14,120 rows after removing identical consecutive OHLCV rows
- **Final modelling dataset:** 6,800 rows (1,360 per ticker), covering 2015-01-02 to 2020-05-28
- **Sentiment:** VADER daily aggregates; a FinBERT pipeline and pilot/comparison scripts are also included in the project materials
- **Target:** Next-session direction, with sentiment shifted by one retained session per ticker

## Features and models

Market features include daily return, intraday return, daily range, and volume change. Sentiment features include positive, negative and neutral probabilities, confidence, net sentiment, tweet count, and a tweet-coverage indicator.

Models evaluated:
- Majority-class dummy baseline
- Logistic Regression with standard scaling
- Random Forest

Evaluation uses expanding-window annual tests for 2016–2019 and compares market-only, sentiment-only, and combined feature sets. Bootstrap analysis is used to assess changes in AUC.

## Main finding

In this experimental setup, adding aggregated tweet sentiment did **not** produce a consistent improvement over market-only features.

The combined Logistic Regression minus market-only Logistic Regression AUC differences were:
- 2016: -0.0085
- 2017: -0.0037
- 2018: +0.0008
- 2019: -0.0054

The bootstrap confidence intervals included zero. These results do not establish that sentiment is universally useless; they indicate that this particular dataset, feature construction, and evaluation design did not demonstrate a reliable incremental benefit.

## Repository structure

```text
src/
  data_extraction/
  sentiment_analysis/
  data_preprocessing/
  feature_engineering/
  model_evaluation/
docs/
reports/
notebooks/
results/
```

The source scripts are grouped by purpose. Some are exploratory, pilot, or diagnostic alternatives rather than steps in one mandatory linear pipeline. See the script comments and the project report for details.

## Reproducibility notes

The original raw Kaggle files are not included. Place the required source files in the working directory before running the relevant extraction and preprocessing scripts. Exact dataset uploader/version provenance was not retained in the project materials, so it is intentionally not guessed here.

A typical high-level workflow is:

1. Extract and map tweets to the five tickers.
2. Run sentiment experiments (VADER and the FinBERT pilot/full pipeline).
3. Combine FinBERT outputs and build daily sentiment aggregates.
4. Clean the stock-price data.
5. Build the final prediction dataset using the v2 builder.
6. Audit the dataset and run the evaluation/diagnostic scripts.

## Important limitations

- Price-row cleaning removes identical consecutive OHLCV rows heuristically; it is not an exchange-calendar validation process.
- The sentiment pipeline's tweet-count denominator may include empty texts even where probability values are missing.
- The target construction contains 17 exact-zero next-session returns assigned to class 0; this should be interpreted with care.
- The annual split design does not purge training rows whose next-session target date crosses a test boundary.
- A manual sentiment-review file was not available, so no human-labelled sentiment-accuracy claim is made.
- This is a five-stock historical experiment, not evidence of causal effects or a trading strategy's profitability.

## Source recovery

The Python scripts in this repository were recovered from the source-code appendix in the project report, normalized for formatting, and syntax-checked. They may not be byte-for-byte identical to an earlier local archive.

## Disclaimer

For academic and educational purposes only. This project is not investment advice and does not demonstrate a profitable trading strategy.
