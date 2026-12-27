# Data Dictionary

This document describes the datasets included in the Financial Markets Tweet Prediction project.

## 1. Final Prediction Dataset

File: `data/processed/stock_prediction_dataset_v2.csv`

Contains 6,800 observations across five selected companies, with 1,360 observations per ticker.

| Column | Description |
|---|---|
| ticker_symbol | Stock ticker identifier |
| day_date | Current trading-session date |
| close_value | Closing stock price |
| volume | Trading volume |
| open_value | Opening stock price |
| high_value | Highest stock price during the session |
| low_value | Lowest stock price during the session |
| date | Date associated with the sentiment features |
| daily_return | Close-to-close return relative to the previous retained session |
| intraday_return | Return from opening to closing price |
| daily_range | High-low price range divided by closing price |
| volume_change | Relative change in volume from the previous retained session |
| next_date | Date of the next retained trading session |
| next_close | Closing price of the next retained session |
| next_return | Return between current and next retained session |
| target_up | Binary target: 1 if next_return is positive, otherwise 0 |
| tweet_count | Number of tweets represented in the daily sentiment aggregate |
| avg_positive | Mean positive sentiment probability |
| avg_negative | Mean negative sentiment probability |
| avg_neutral | Mean neutral sentiment probability |
| avg_confidence | Mean sentiment confidence |
| net_sentiment | Average positive probability minus average negative probability |
| has_tweets | Indicator of sentiment coverage |

### Target definition

The prediction target is whether the next retained trading session's closing price is higher than the current session's closing price.

- 1: Next-session return is positive.
- 0: Next-session return is zero or negative.

Sentiment features are shifted by one retained session within each ticker to reduce same-session information leakage.

Missing sentiment values in the final modelling table are filled with zero.

## 2. Cleaned Stock Prices

File: `data/interim/clean_stock_prices.csv`

Contains cleaned daily OHLCV observations.

| Column | Description |
|---|---|
| ticker_symbol | Stock ticker identifier |
| day_date | Trading-session date |
| close_value | Closing stock price |
| volume | Trading volume |
| open_value | Opening stock price |
| high_value | Highest stock price |
| low_value | Lowest stock price |

Consecutive identical OHLCV records were removed using the project's duplicate-record heuristic.

## 3. Daily Sentiment Dataset

File: `data/interim/daily_sentiment.csv`

Contains daily sentiment aggregates by company and calendar date.

| Column | Description |
|---|---|
| ticker_symbol | Stock ticker identifier |
| date | Calendar date |
| tweet_count | Number of tweets represented in the aggregate |
| avg_positive | Mean positive sentiment probability |
| avg_negative | Mean negative sentiment probability |
| avg_neutral | Mean neutral sentiment probability |
| avg_confidence | Mean sentiment confidence |
| net_sentiment | Average positive probability minus average negative probability |

Sentiment probabilities are generated using the FinBERT sentiment-analysis pipeline and aggregated by ticker and date.

## 4. Selected Companies

| Company | Ticker |
|---|---|
| Apple | AAPL |
| Amazon | AMZN |
| Alphabet | GOOG |
| Microsoft | MSFT |
| Tesla | TSLA |

## 5. Important Notes

- These datasets are intended for academic research and reproducibility.
- The final prediction dataset is the primary modelling input.
- The interim datasets support the preprocessing and feature-engineering workflow.
- Sentiment features are predictive inputs, not evidence of causal relationships.
- The project does not claim trading profitability.
- Refer to the main README and project report for methodology, evaluation and limitations.
