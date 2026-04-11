import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import joblib
import matplotlib.pyplot as plt

# === 1. Parâmetros ===
input_dir = './pre_processing/dados_processados_csv'
n_future = 5
n_targets = 2
batch_size = 24
epochs = 100
patience = 10

# === 2. Carregar os dados pré-processados ===
X_train = pd.read_csv(os.path.join(input_dir, 'X_train.csv')).values
X_test  = pd.read_csv(os.path.join(input_dir, 'X_test.csv')).values
y_train = pd.read_csv(os.path.join(input_dir, 'y_train.csv')).values
y_test  = pd.read_csv(os.path.join(input_dir, 'y_test.csv')).values

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

# === 3. Definir o modelo MLP ===
model = Sequential([
    Dense(200, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.15),
    Dense(100, activation='relu'),
    Dropout(0.07),
    Dense(50, activation='relu'),
    Dense(n_future * n_targets, activation='linear')
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.summary()

# === 4. Callbacks ===
os.makedirs('checkpoints', exist_ok=True)
checkpoint_path = 'checkpoints/bp_model.h5'

callbacks = [
    EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True),
    ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True)
]

# === 5. Treinar o modelo ===
history = model.fit(
    X_train, y_train,
    validation_split=0.1,
    epochs=epochs,
    batch_size=batch_size,
    callbacks=callbacks,
    verbose=2
)

# === 6. Gráfico de erro ao longo das épocas ===
def plot_training_history(history):
    plt.figure(figsize=(14, 5))

    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss (MSE)', marker='o')
    plt.plot(history.history['val_loss'], label='Val Loss (MSE)', marker='o')
    plt.title('Evolução do Erro Quadrático Médio (MSE)')
    plt.xlabel('Épocas')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    # MAE
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Train MAE', marker='o')
    plt.plot(history.history['val_mae'], label='Val MAE', marker='o')
    plt.title('Evolução do Erro Absoluto Médio (MAE)')
    plt.xlabel('Épocas')
    plt.ylabel('MAE')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig('grafico_bp.png')
    plt.show()

plot_training_history(history)

# === 7. Avaliação ===
test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTeste MSE: {test_loss:.6f} — Teste MAE: {test_mae:.6f}")

# === 8. Previsões (ainda escalonadas) ===
y_pred_scaled = model.predict(X_test)

# === 9. Reformatar para (n_samples, n_future, n_targets) ===
y_pred_scaled = y_pred_scaled.reshape(-1, n_future, n_targets)
y_test_reshaped = y_test.reshape(-1, n_future, n_targets)

# === 10. Inverso da normalização ===
scaler_y = joblib.load('pre_processing/dados_processados_pkl/scaler_y.pkl')

y_pred_scaled_2d = y_pred_scaled.reshape(-1, n_targets)
y_test_scaled_2d = y_test_reshaped.reshape(-1, n_targets)

y_pred_real = scaler_y.inverse_transform(y_pred_scaled_2d)
y_test_real = scaler_y.inverse_transform(y_test_scaled_2d)

y_pred_real = y_pred_real.reshape(-1, n_future, n_targets)
y_test_real = y_test_real.reshape(-1, n_future, n_targets)

# === 11. Exibir previsões reais vs esperadas ===
for i in range(1):
    print(f"\nAmostra {i+1} (valores reais):")
    print("  Real:", y_test_real[i])
    print("  Pred :", y_pred_real[i])

# === 12. [NOVO] Previsão para os PRÓXIMOS 5 DIAS ===
X_input = X_test[-1].reshape(1, -1)  # Último vetor de entrada disponível

y_future_pred_scaled = model.predict(X_input)
y_future_pred_scaled = y_future_pred_scaled.reshape(n_future, n_targets)
y_future_pred_real = scaler_y.inverse_transform(y_future_pred_scaled)

print("\nPrevisão para os PRÓXIMOS 5 DIAS:")
for i in range(n_future):
    print(f"Dia +{i+1}: {y_future_pred_real[i]}")
