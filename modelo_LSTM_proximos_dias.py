import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import joblib
import matplotlib.pyplot as plt

# === 1. Parâmetros ===
input_dir = './pre_processing/dados_processados_csv'
n_past = 30
n_features = 7
n_future = 5
n_targets = 2
batch_size = 32
epochs = 100
patience = 10

# === 2. Carregar os dados ===
X_train_flat = pd.read_csv(os.path.join(input_dir, 'X_train.csv')).values
X_test_flat  = pd.read_csv(os.path.join(input_dir, 'X_test.csv')).values
y_train = pd.read_csv(os.path.join(input_dir, 'y_train.csv')).values
y_test  = pd.read_csv(os.path.join(input_dir, 'y_test.csv')).values

# === 3. Remodelar X para 3D ===
X_train = X_train_flat.reshape(-1, n_past, n_features)
X_test  = X_test_flat.reshape(-1, n_past, n_features)

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

# === 4. Criar o modelo LSTM ===
model = Sequential([
    LSTM(256, activation='relu', return_sequences=False, input_shape=(n_past, n_features)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dropout(0.1),
    Dense(64, activation='relu'),
    Dense(n_future * n_targets, activation='linear')
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.summary()

# === 5. Callbacks ===
os.makedirs('checkpoints', exist_ok=True)
checkpoint_path = 'checkpoints/lstm_model.h5'

callbacks = [
    EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
    ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True)
]

# === 6. Treinar o modelo ===
history = model.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=epochs,
    batch_size=batch_size,
    callbacks=callbacks,
    verbose=2
)

# === 7. Gráfico de treino ===
def plot_training_history(history):
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss', marker='o')
    plt.plot(history.history['val_loss'], label='Val Loss', marker='o')
    plt.title('Erro Quadrático Médio (MSE)')
    plt.xlabel('Épocas')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Train MAE', marker='o')
    plt.plot(history.history['val_mae'], label='Val MAE', marker='o')
    plt.title('Erro Absoluto Médio (MAE)')
    plt.xlabel('Épocas')
    plt.ylabel('MAE')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig('grafico_treinamento_lstm.png')
    plt.show()

plot_training_history(history)

# === 9. Avaliação ===
test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTeste MSE: {test_loss:.6f} — Teste MAE: {test_mae:.6f}")

# === 10. Previsões escalonadas ===
y_pred_scaled = model.predict(X_test)

# === 11. Reformatar e inverter escala ===
y_pred_scaled = y_pred_scaled.reshape(-1, n_future, n_targets)
y_test_reshaped = y_test.reshape(-1, n_future, n_targets)

scaler_y = joblib.load('pre_processing/dados_processados_pkl/scaler_y.pkl')

y_pred_scaled_2d = y_pred_scaled.reshape(-1, n_targets)
y_test_scaled_2d = y_test_reshaped.reshape(-1, n_targets)

y_pred_real = scaler_y.inverse_transform(y_pred_scaled_2d)
y_test_real = scaler_y.inverse_transform(y_test_scaled_2d)

y_pred_real = y_pred_real.reshape(-1, n_future, n_targets)
y_test_real = y_test_real.reshape(-1, n_future, n_targets)

# === 12. Mostrar comparação de uma amostra ===
for i in range(1):
    print(f"\nAmostra {i+1} (valores reais):")
    print("  Real:", y_test_real[i])
    print("  Pred :", y_pred_real[i])

# === 13. Previsão dos 5 dias futuros após o último dado real ===
print("\n=== Previsão para os 5 dias futuros (após o último dado) ===")

# Pega a última sequência do X_test
last_sequence = X_test[-1]  # (30, 7)

# Adiciona dimensão para batch
input_seq_reshaped = last_sequence.reshape(1, n_past, n_features)

# Faz a previsão
future_scaled = model.predict(input_seq_reshaped)
future_scaled = future_scaled.reshape(n_future, n_targets)

# Inverter a escala
future_real = scaler_y.inverse_transform(future_scaled)

# Mostrar os resultados
for i, day in enumerate(future_real, 1):
    print(f"Dia +{i}: {day}")

# === 14. Pausa final ===
input("\nPressione Enter para terminar e fechar o gráfico...")
