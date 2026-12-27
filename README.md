# Prediction of Financial Markets Based on Tweets

**Research question:** Does aggregated financial-tweet sentiment improve next-session stock-direction prediction beyond features derived from recent market prices?

This project combines company-associated tweets, FinBERT sentiment probabilities, daily OHLCV data and supervised learning to compare **market-only**, **sentiment-only** and **combined** feature sets. It is an empirical prediction study—not a causal analysis and not a profitable-trading-strategy claim.

## At a glance

- **Companies:** Apple (AAPL), Amazon (AMZN), Alphabet (GOOG), Microsoft (MSFT) and Tesla (TSLA).
- **Tweet records:** 4,008,876 company-associated rows extracted from the supplied Kaggle files.
- **Price data:** 17,528 original rows; 14,120 rows after the project's repeated-OHLCV cleaning heuristic.
- **Final modelling table:** 6,800 rows (1,360 per selected ticker), dated 2015-01-02 to 2020-05-28.
- **NLP:** pretrained `ProsusAI/finbert` sentiment inference, aggregated by ticker and calendar date.
- **Classifiers:** Logistic Regression and Random Forest, compared with a majority-class baseline in supporting evaluations.
- **Evaluation:** chronological, expanding-window annual tests for 2016–2019; date-block bootstrap for AUC differences.

## Main finding

The experiments did **not** show a consistent improvement from adding aggregated tweet sentiment to market-derived features. Across the four annual test periods, combined-model AUC differences versus market-only Logistic Regression were -0.0085 (2016), -0.0037 (2017), +0.0008 (2018) and -0.0054 (2019). The reported bootstrap confidence intervals included zero in all four periods. The result is therefore inconclusive about incremental predictive value under this particular data, feature construction and evaluation setup.

ROC-AUC measures ranking quality; it is not a measure of trading profitability. No claim is made about returns after transaction costs, slippage, position sizing or risk controls.

## Repository structure

```text
src/
  data_extraction/       # Join tweet text to selected company tickers
  sentiment_analysis/    # FinBERT, VADER pilot, manual-review utilities, aggregation
  data_preprocessing/    # OHLCV cleaning
  feature_engineering/   # Prediction datasets and consistency audit
  model_evaluation/      # Annual comparisons, diagnostics and bootstrap analysis
data/
  interim/               # Cleaned prices and daily sentiment
  processed/             # Final v2 prediction dataset
reports/                 # Final project report
DATA_DICTIONARY.md       # Definitions and notes for committed datasets
```

The 22 scripts are grouped by purpose. They are **not** one single linear execution sequence: some are pilot, exploratory, diagnostic or alternative evaluation scripts. The principal workflow is outlined below.

## Workflow

1. Place the source files `Tweet.csv`, `Company_Tweet.csv` and `CompanyValues.csv` in your working data directory.
2. Run `src/data_extraction/extract_tweets.py` to create `five_companies_tweets.csv` for AAPL, AMZN, GOOG, MSFT and TSLA.
3. Use `src/sentiment_analysis/test_finbert.py` and `pilot_finbert.py` for a small model sanity check. `compare_sentiment.py`, `label_tweets.py` and `evaluate_sentiment.py` are pilot/review utilities; completed manual labels and their evaluation output are not included.
4. Run `src/sentiment_analysis/run_finbert_full.py` to infer sentiment in chunks, then `combine_finbert.py` to combine the chunk outputs.
5. Run `src/sentiment_analysis/build_daily_sentiment.py` to aggregate tweet-level predictions by ticker and date.
6. Run `src/data_preprocessing/clean_stock_prices.py` to create the cleaned OHLCV file.
7. Run `src/feature_engineering/build_prediction_dataset_v2.py` to construct the final v2 modelling dataset. `build_prediction_dataset.py` is an earlier alternative.
8. Run `audit_dataset.py` to check date, next-session, return and target consistency.
9. Run the evaluation scripts in `src/model_evaluation/` as required. The annual evaluation and bootstrap scripts are the main result-generating analyses; the remaining scripts provide comparisons and diagnostics.

The scripts use filenames as inputs/outputs and may expect to be launched with the relevant CSV files in the current working directory. Review each script's constants and paths before running. The raw Kaggle source files and generated multi-million-row tweet-level datasets are not committed here. Three curated datasets are included: `data/interim/clean_stock_prices.csv`, `data/interim/daily_sentiment.csv` and `data/processed/stock_prediction_dataset_v2.csv`. See `DATA_DICTIONARY.md` for their contents and definitions.

## Environment

Python 3.10 or newer is recommended. Install the listed dependencies:

```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\\Scripts\\activate    # Windows
pip install -r requirements.txt
```

FinBERT inference downloads the pretrained model on first use and can require substantial disk space and memory. The full inference script selects Apple MPS, CUDA or CPU depending on availability.

## Feature construction

Market features:

- Daily return: `close(t) / close(previous retained session) - 1`
- Intraday return: `(close(t) - open(t)) / open(t)`
- Daily range: `(high(t) - low(t)) / close(t)`
- Volume change: `volume(t) / volume(previous retained session) - 1`

Sentiment features include daily mean positive, negative and neutral probabilities, mean confidence, net sentiment (`avg_positive - avg_negative`) and tweet count. The v2 dataset shifts sentiment by one retained session within each ticker and includes a `has_tweets` coverage indicator. Missing sentiment values are filled with zero in the final modelling table.

The target is whether the next retained session's close is higher than the current close. In the executable expression, `next_return > 0` maps to class 1 and every other non-missing return—including an exact zero—maps to class 0.

## Important limitations and interpretation notes

- **Timing:** shifting sentiment by one retained session reduces same-day timing risk, but does not replace exact tweet-timestamp alignment with market opening/closing times.
- **Train/test boundary:** annual scripts split by feature date. They do not explicitly purge training rows whose next-session outcome date crosses into the test period. A stricter walk-forward evaluation should enforce the outcome-date boundary.
- **Empty tweets:** the full FinBERT script marks empty bodies with missing probabilities. The daily aggregation script's group-size denominator can include such rows even though missing probabilities do not contribute to the sum; this can understate daily averages.
- **Price cleaning:** consecutive identical OHLCV records are removed as a duplicate heuristic. This is not an exchange-calendar validation.
- **Target comment mismatch:** the v2 builder's comment suggests unchanged closes are excluded, but the executable `next_return > 0` expression assigns exact-zero returns to class 0. The final dataset contains 17 exact-zero next-session returns.
- **Manual validation:** the package contains a manual-review workflow, but not a completed human-labelled file. No human-labelled accuracy or VADER–FinBERT agreement percentage is claimed.
- **Data provenance:** the source files are identified as Kaggle datasets, but the exact Kaggle page URL, uploader and dataset version were not preserved in the available project materials.
- **Scope:** five selected companies do not represent the entire market. The project does not establish causality or trading profitability.

## Source-code recovery note

The original ZIP was not available in the working session. The 22 Python files in this repository were recovered from the complete source-code appendix in the project's final report PDF. PDF text extraction introduced typographic quote and indentation artefacts in a few listings; these were normalized so that all 22 files pass Python syntax parsing. This repository version should therefore be treated as a carefully recovered, syntax-checked copy—not a byte-for-byte reproduction of the original ZIP. Compare against the original archive when it becomes available, especially before relying on the scripts for a fresh full-data run.

## Project materials

- `reports/Project_Report.pdf` — final written report.
- `DATA_DICTIONARY.md` — descriptions of the committed datasets, feature definitions and data-handling notes.
- `data/interim/clean_stock_prices.csv` — cleaned OHLCV price data.
- `data/interim/daily_sentiment.csv` — ticker-date aggregated sentiment data.
- `data/processed/stock_prediction_dataset_v2.csv` — final modelling dataset used for prediction.

## Disclaimer

For academic and educational purposes only. Nothing here is investment advice or a recommendation to trade any security.
