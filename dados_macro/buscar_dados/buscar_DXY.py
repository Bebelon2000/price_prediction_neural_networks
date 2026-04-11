import yfinance as yf
import pandas as pd

# Define intervalo de datas
start_date = "2015-05-06"
end_date = "2025-05-06"

# === 1. Buscar DXY ===
dxy = yf.download("DX-Y.NYB", start=start_date, end=end_date, interval="1d")
dxy = dxy[['Close']].rename(columns={'Close': 'DXY'})
dxy.to_csv("dxy_index.csv")
print("✅ Índice DXY salvo como dxy_index.csv")