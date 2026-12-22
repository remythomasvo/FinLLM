# FinLLM

Can four indicators based on NVIDIA’s price and volume predict whether the stock will close higher on the next trading day?

I compared logistic regression, Random Forest, and XGBoost with a simple rule that predicts an increase every day. **The simple rule had the highest validation accuracy.** XGBoost did the best job of recognizing days when the price stayed flat or fell, but it still missed 137 of 180 such days.

The current notebooks use market data only. I plan to test whether adding sentiment from financial news improves the results.

## Validation results

The validation period covers 405 trading days from August 14, 2023 through March 25, 2025. The price rose on 225 of those days.

| Model | Accuracy | Macro-F1 | Correctly identified flat or down days |
| --- | ---: | ---: | ---: |
| Always predict up | **55.56%** | 0.3571 | 0 of 180 |
| Logistic regression | 55.31% | 0.4235 | 16 of 180 |
| Random Forest | 54.32% | 0.4308 | 20 of 180 |
| XGBoost | 54.57% | **0.4889** | **43 of 180** |

Macro-F1 gives both classes equal weight. XGBoost caught 43 flat or down days, but it also missed 47 up days. That left it four correct predictions behind the baseline. These results come from one validation period for one stock. The final 407 observations are reserved for a separate test.

## Reproduce the comparison

Open the two modeling notebooks in Google Colab and run each from top to bottom. Both read the [same CSV](data/nvda_features.csv) directly from this repository. No API key or fresh price download is required.

1. [Logistic regression and the always-up baseline](https://colab.research.google.com/github/remythomasvo/FinLLM/blob/main/notebooks/02_logistic_regression.ipynb) shows the split, scaling, predictions, and confusion matrix.
2. [Random Forest and XGBoost](https://colab.research.google.com/github/remythomasvo/FinLLM/blob/main/notebooks/03_tree_models.ipynb) compares the tree models on the same validation dates.

The [data preparation notebook](notebooks/01_market_data.ipynb) documents how I created the dataset with `yfinance` and pandas. Historical prices can change when the provider revises adjustments. Use the saved CSV to compare against the table above. The validation results were reproduced using the saved CSV with Python 3.12, pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0, and XGBoost 3.5.0.

## How the experiment works

- **Inputs.** I calculated one-day and five-day returns, the rolling standard deviation of daily returns over 20 sessions, and daily volume divided by its 20-session average.
- **Target.** A row is labeled 1 if the next adjusted close is higher than the current close and 0 otherwise. The models never receive `NextDayClose` as an input.
- **Time split.** I sorted 2,708 observations by date and split them chronologically. I dropped the last row of both training and validation because each label uses the next day’s close. That left 1,894 training rows, 405 validation rows, and 407 test rows.
- **Scaling.** I fit the logistic regression scaler on the training set alone. The tree models use the four original features.

Next, I want to compare these models with versions that use news published by the prediction cutoff. Keeping the same dates and baseline will help isolate what the headlines add.
