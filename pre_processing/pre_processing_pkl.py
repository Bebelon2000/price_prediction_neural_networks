import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

# === 1. Carregar o dataset ===
df = pd.read_csv('/dados_macro/dados_juntos/dados_finais_preenchidos.csv', parse_dates=['Date'])
df = df.sort_values('Date')
df.set_index('Date', inplace=True)

# === 2. Separar features (X) e targets (y) ===
target_cols = ['usd_eur', 'jpy_eur']
feature_cols = [col for col in df.columns if col not in target_cols]

X = df[feature_cols]
y = df[target_cols]

# === 3. Normalização com MinMaxScaler ===
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

# === 4. Criar janelas temporais ===
n_past = 30    # Número de dias anteriores (input)
n_future = 5   # Número de dias futuros a prever (output)

X_windows = []
y_windows = []

for i in range(n_past, len(X_scaled) - n_future + 1):
    X_windows.append(X_scaled[i - n_past:i])
    y_windows.append(y_scaled[i:i + n_future])

X_windows = np.array(X_windows)
y_windows = np.array(y_windows)

print("Formato de X_windows:", X_windows.shape)  # (samples, 30, n_features)
print("Formato de y_windows:", y_windows.shape)  # (samples, 5, 2)

# === 5. Dividir entre treino e teste (sem embaralhar) ===
train_size = int(0.8 * len(X_windows))

X_train = X_windows[:train_size]
X_test = X_windows[train_size:]
y_train = y_windows[:train_size]
y_test = y_windows[train_size:]

print("Train:", X_train.shape, y_train.shape)
print("Test:", X_test.shape, y_test.shape)

# === 6. Criar diretório de saída ===
output_dir = 'dados_processados_pkl'
os.makedirs(output_dir, exist_ok=True)

# === 7. Salvar os dados_macro e os scalers ===
np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
np.save(os.path.join(output_dir, 'X_test.npy'), X_test)
np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
np.save(os.path.join(output_dir, 'y_test.npy'), y_test)

joblib.dump(scaler_X, os.path.join(output_dir, 'scaler_X.pkl'))
joblib.dump(scaler_y, os.path.join(output_dir, 'scaler_y.pkl'))

print(f"✅ Todos os dados_macro foram salvos em: {output_dir}")
