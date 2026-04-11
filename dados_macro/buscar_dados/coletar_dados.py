import yfinance as yf
import pandas as pd
from fredapi import Fred
import requests
from datetime import datetime

# Configurações
start_date = "2010-01-01"
end_date = datetime.now().strftime("%Y-%m-%d")

# 1. Taxas de câmbio (Yahoo Finance)
def fetch_fx_rates():
    tickers = ["EURUSD=X", "EURJPY=X"]  # USD/EUR e JPY/EUR
    data = yf.download(tickers, start=start_date, end=end_date)["Close"]
    data.columns = ["USD/EUR", "JPY/EUR"]
    return data.reset_index()

# 2. Dados macroeconômicos (FRED para USD, ECB para EUR, BoJ para JPY)
def fetch_macro_data():
    fred = Fred(api_key="8424043b044d5dd655bcdcf5280ae7e3")  # Obtenha uma chave em https://fred.stlouisfed.org/docs/api/api_key.html
    boj_api = "https://www.stat-search.boj.or.jp/ssi/html/nme_R010_.htm"  # Exemplo (simplificado)
    ecb_api = "https://sdw-wsrest.ecb.europa.eu/service/data/EXR"  # API do ECB


    # Dados dos EUA (USD)
    usd_data = {
        "GDP_USD": fred.get_series("GDP", observation_start=start_date),
        "CPI_USD": fred.get_series("CPIAUCSL", observation_start=start_date),
        "INTEREST_RATE_USD": fred.get_series("FEDFUNDS", observation_start=start_date),
    }

    # Dados da Zona do Euro (EUR) - API ECB (exemplo simplificado)
    eur_data = pd.DataFrame({
        "GDP_EUR": [requests.get(f"{ecb_api}/M.Q.Y.N.GDP.W0.S1.S1.B.B1GQ._Z._Z._Z.EUR.LR.N").json()],  # Placeholder
        "CPI_EUR": [requests.get(f"{ecb_api}/M.M.U2.Y.R.A2C.CA000.C.PC_ANN").json()],  # Placeholder
    })

    jpy_data = pd.DataFrame({
        "GDP_JPY": [requests.get(boj_api).json()],  # Placeholder
        "CPI_JPY": [requests.get(boj_api).json()],  # Placeholder
    })
    # Dados do Japão (JPY) - API BoJ (exemplo simplificado)


    # Combinar todos os dados_macro macro
    macro_data = pd.concat([
        pd.DataFrame(usd_data),
        eur_data,
        jpy_data
    ], axis=1).ffill().reset_index()
    return macro_data

# Executar coleta
fx_data = fetch_fx_rates()
macro_data = fetch_macro_data()

# Combinar dados_macro
full_data = pd.merge(fx_data, macro_data, on="Date", how="left")

# Salvar
full_data.to_csv("dados_completos.csv", index=False)
print("Dados salvos em 'dados_completos.csv'.")