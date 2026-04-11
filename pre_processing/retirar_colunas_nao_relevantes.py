import pandas as pd

# Carregar o arquivo com os dados_macro combinados
input_path = r'/dados_macro\processed\dados_finais.csv'
df = pd.read_csv(input_path, parse_dates=['Date'], index_col='Date')

# Remover as colunas específicas
cols_to_remove = ['day_of_week', 'month', 'quarter']
df_clean = df.drop(columns=cols_to_remove, errors='ignore')  # errors='ignore' evita erro se coluna não existir

# Salvar o novo arquivo sem as colunas
output_path = r'/dados_macro\processed\dados_finais_sem_features.csv'
df_clean.to_csv(output_path)

print(f"Colunas removidas: {cols_to_remove}")
print(f"Novo arquivo salvo em: {output_path}")
print("\nEstrutura do novo dataset:")
print(df_clean.head())