import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

# === 1. Carregar o dataset ===
df = pd.read_csv(
    'C:/Users/berna/Redes_neurais_artificiais_trabalho/Trabalho_Final_RNA_corrigido_versao310/dados_macro/dados_juntos/dados_finais_preenchidos.csv',
    parse_dates=['Date']
)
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
    X_window = X_scaled[i - n_past:i].flatten()
    y_window = y_scaled[i:i + n_future].flatten()

    X_windows.append(X_window)
    y_windows.append(y_window)

X_windows = np.array(X_windows)
y_windows = np.array(y_windows)

print("Formato de X_windows:", X_windows.shape)  # (samples, 30*n_features)
print("Formato de y_windows:", y_windows.shape)  # (samples, 5*2)

# === 5. Dividir entre treino e teste (sem embaralhar) ===
train_size = int(0.8 * len(X_windows))

X_train = X_windows[:train_size]
X_test = X_windows[train_size:]
y_train = y_windows[:train_size]
y_test = y_windows[train_size:]

print("Train:", X_train.shape, y_train.shape)
print("Test:", X_test.shape, y_test.shape)

# === 6. Criar diretório de saída ===
output_dir = 'dados_processados_csv'
os.makedirs(output_dir, exist_ok=True)

# === Criar nomes das colunas para X (30 dias para cada feature)
X_column_names = []
for t in range(n_past):
    for col in feature_cols:
        X_column_names.append(f"{col}_t-{n_past - t}")

# === Criar nomes das colunas para y (5 dias para cada target)
y_column_names = []
for t in range(1, n_future + 1):
    for col in target_cols:
        y_column_names.append(f"{col}_t+{t}")

pd.DataFrame(X_train, columns=X_column_names).to_csv(os.path.join(output_dir, 'X_train.csv'), index=False)
pd.DataFrame(X_test, columns=X_column_names).to_csv(os.path.join(output_dir, 'X_test.csv'), index=False)
pd.DataFrame(y_train, columns=y_column_names).to_csv(os.path.join(output_dir, 'y_train.csv'), index=False)
pd.DataFrame(y_test, columns=y_column_names).to_csv(os.path.join(output_dir, 'y_test.csv'), index=False)


print(f"✅ Todos os dados_macro foram salvos em CSV em: {output_dir}")
