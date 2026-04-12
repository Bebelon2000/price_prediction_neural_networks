# 💹 Forex Price Prediction with Deep Neural Networks: LSTM vs. MLP Comparison

A Deep Learning project focused on predicting the price variation of **USD/EUR** and **USD/JPY** currency pairs for a 5-day horizon. Unlike simple price-prediction models, this project utilizes a **multivariate approach**, integrating key macroeconomic indicators to capture the fundamental drivers of the Forex market.

## 🎯 Project Objective
The goal is to leverage a 30-day window of historical market and economic data (7 features) to forecast the exchange rates for the next 5 business days simultaneously.

## 📊 Dataset & Feature Engineering
The model is trained on a comprehensive dataset spanning from **January 2010** to the present, combining currency price action with global macroeconomic signals.

### Feature Composition (Multivariate Input):
The input vector includes 7 primary features derived from the following macroeconomic sources:

| Category | Indicator | File Source | Impact on Forex |
| :--- | :--- | :--- | :--- |
| **Price Action** | USD/EUR & USD/JPY | `usd_eur.csv`, `jpy_eur.csv` | Direct historical price trends. |
| **Market Index** | US Dollar Index (DXY) | `dxy.csv` | Measures USD strength against a basket of currencies. |
| **Stock Market** | S&P 500 Index | `sp500.csv` | Reflects global risk appetite and investor sentiment. |
| **Economic Growth** | GDP (US & Eurozone) | `us_gdp.csv`, `euro_gdp.csv` | Fundamental indicator of currency strength. |
| **Monetary Policy** | US Interest Rates | `us_interest_rate.csv` | High rates often attract foreign capital. |
| **Inflation** | CPI (US & Eurozone) | `us_inflation.csv`, `euro_cpi.csv` | Influences central bank decisions on interest rates. |

---

## 🤖 Neural Network Architecture & Performance
This section details the internal structure and performance of the implemented models. Both networks were trained on a dataset of **4,472 samples** covering 15 years of market data.

### 1. MLP / Backpropagation Model
* **Complexity:** 67,860 trainable parameters.
* **Architecture:** 3 Dense layers with decreasing dimensionality (200 -> 100 -> 50) and Dropout layers (0.15 and 0.07) to prevent overfitting on market noise.
* **Input:** Flattened 210-feature vector (30 days × 7 features).

```text
Model Summary (MLP):
- Layer 1 (Dense): 200 units (42,200 params)
- Layer 2 (Dense): 100 units (20,100 params)
- Layer 3 (Dense): 50 units (5,050 params)
- Output (Dense): 10 units (510 params)

