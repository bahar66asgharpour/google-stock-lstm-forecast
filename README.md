# Google Stock Next-Day Forecast with LSTM

An LSTM model that predicts the **next-day return** of Alphabet Class C (GOOG) stock from the previous 60 trading days, and is evaluated honestly against a naive baseline ("tomorrow = today").

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bahar66asgharpour/google-stock-lstm-forecast/blob/main/lstm_google_stock.ipynb)

## Result

**The LSTM did not beat the naive baseline.**

| Metric (test set, ~407 days) | LSTM | Naive (tomorrow = today) |
|---|---|---|
| RMSE (USD) | 5.988 | 5.969 |
| MAE (USD) | 4.054 | 4.051 |
| MAPE | 1.42% | 1.42% |

- Skill score vs naive: **≈ -0.007** (above 0 would mean the LSTM is better).
- Directional accuracy: **≈ 53%**, against about 51.5% for the baseline "always predict up". This gap is small and unstable (the rolling 60-day accuracy swings between roughly 38% and 68%), so it is not evidence of real skill.
- The cumulative advantage over the naive guess rises until early 2026, then falls back below zero.

Daily stock returns are close to random noise, so this outcome is common. The project's value is the evaluation setup, not a trading signal.

## Data

import yfinance as yf

df = yf.Ticker("GOOG").history(start="2016-01-01", end="2026-11-28")   # end is exclusive

df.to_csv("Google.csv")


- Source: **- Source: Yahoo Finance via the [`yfinance`](https://github.com/ranaroussi/yfinance) library, ticker `GOOG` (Alphabet Class C), daily prices adjusted for splits and dividends. See https://finance.yahoo.com/quote/GOOG/history/**

## Method

- **Target:** next-day log return of the closing price. Predictions are converted back to price as `last_close × exp(predicted_return)`.
- **Features (60-day window):** daily log return, high-low range, open-close gap, volume change, 5-day mean return, 10-day return volatility.
- **Split:** chronological 70% train / 15% validation / 15% test, no shuffling. Scalers are fitted on the training part only, to avoid leakage.
- **Model:** two stacked LSTM layers (64 and 32 units) with 20% dropout, a small dense head, MSE loss, Adam optimizer, early stopping and learning-rate reduction on plateau.
- **Evaluation:** RMSE, MAE, MAPE and directional accuracy in price space, compared with the naive baseline, plus plots of cumulative advantage over naive and rolling directional accuracy.

## How to run

### In Google Colab (easiest)

1. Click the **Open In Colab** badge above.
2. Upload `Google.csv` to the Colab files panel (it should end up at `/content/Google.csv`).
3. Choose **Runtime → Run all**.

Colab already includes the required libraries.

### Locally

```bash
pip install tensorflow pandas numpy scikit-learn matplotlib
```

Put `Google.csv` next to the notebook, change `CSV_PATH` in the notebook to `"Google.csv"`, and run the cells in order.

## Files

| File | Description |
|---|---|
| `lstm_google_stock.ipynb` | Main notebook: data prep, model, evaluation plots |
| `Google.csv` | Daily price data |
| `google_stock_price_forecast_using_lstm_.py` | Script export of the notebook |

## Disclaimer

This project is for learning and research only. It is **not financial advice**, and the model should not be used to make trading decisions.
