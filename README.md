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

## 🧠 Model Architectures

### 1. LSTM (Long Short-Term Memory)
State-of-the-art for sequence modeling, designed to remember long-term dependencies in volatile financial markets.
* **Input Shape:** 3D Tensor $(Samples, 30, 7)$.
* **Architecture:** 256 LSTM units, followed by dense layers with Dropout for regularization.
* **Optimization:** Adam optimizer paired with **Huber Loss** to minimize the impact of market outliers.

### 2. MLP (Backpropagation)
A dense feed-forward network used as a baseline to evaluate performance without temporal memory.
* **Layers:** 3 Hidden Layers (200, 100, 50 neurons).
* **Regularization:** Strategic use of **Dropout** (15% and 7%) to combat overfitting.

---

## 🛠️ Technical Implementation
* **Framework:** TensorFlow/Keras, Pandas, and Scikit-learn.
* **Multi-Step Forecasting:** The model outputs 10 values ($5 \text{ days} \times 2 \text{ currency pairs}$) simultaneously.
* **Data Scaling:** Features are normalized using `MinMaxScaler`. Predictions are converted back to real-world currency values via inverse scaling.

## 📈 Performance Results
The models were evaluated using **Mean Squared Error (MSE)** and **Mean Absolute Error (MAE)** to ensure accuracy across different market conditions.

| Model | Loss Function | Training Insight |
| :--- | :--- | :--- |
| **MLP** | MSE | Faster convergence but more sensitive to market noise. |
| **LSTM** | Huber Loss | Better stability and generalization across economic cycles. |

## 📁 Repository Structure
```text
├── dados_macro/        # Raw macroeconomic CSVs (Jan 2010 - Present)
├── checkpoints/        # Saved model weights (.h5)
├── pre_processing/     # Merged datasets and scaling objects (.pkl)
├── scripts/
│   ├── modelo_BP.py    # MLP / Backpropagation implementation
│   └── modelo_LSTM.py  # LSTM architecture and future forecasting
└── results/            # Performance plots (Loss & MAE)
