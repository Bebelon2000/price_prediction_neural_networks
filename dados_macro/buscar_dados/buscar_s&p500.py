import yfinance as yf
import pandas as pd
from datetime import datetime

# Ticker do S&P 500
ticker = "^GSPC"

# Datas
start_date = "1900-01-01"
end_date = datetime.today().strftime("%Y-%m-%d")

# Download dos dados
sp500_data = yf.download(ticker, start=start_date, end=end_date)

# Selecionar apenas a coluna 'Close' e resetar o índice
sp500_close = sp500_data[["Close"]].reset_index()

# Salvar em CSV
sp500_close.to_csv("sp500_close.csv", index=False)

print("Valores de fechamento do S&P 500 salvos em 'sp500_close.csv'.")
