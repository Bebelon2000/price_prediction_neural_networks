import os
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Configuração de diretórios
base_dir = r'C:\Users\berna\Redes_neurais_artificiais_trabalho\Trabalho_Final_RNA_corrigido_versao310\dados_macro'
output_dir = os.path.join(base_dir, 'dados_juntos')
os.makedirs(output_dir, exist_ok=True)

# 2. Configuração dos arquivos
file_config = {
    'dxy.csv': {'value_col': 'Close', 'rename': 'dxy'},
    'euro_cpi.csv': {'value_col': 'Value', 'rename': 'euro_cpi'},
    'euro_gdp.csv': {'value_col': 'Value', 'rename': 'euro_gdp'},
    'jpy_eur.csv': {'value_col': 'Close', 'rename': 'jpy_eur'},
    'sp500.csv': {'value_col': 'Close', 'rename': 'sp500'},
    'us_gdp.csv': {'value_col': 'Value', 'rename': 'us_gdp'},
    'us_inflation.csv': {'value_col': 'Value', 'rename': 'us_inflation'},
    'us_interest_rate.csv': {'value_col': 'Value', 'rename': 'us_interest_rate'},
    'usd_eur.csv': {'value_col': 'Close', 'rename': 'usd_eur'}
}


# 3. Funções de carregamento
def load_single_file(file_path, config):
    try:
        df = pd.read_csv(file_path, parse_dates=['Date'], index_col='Date')
        if config['value_col'] in df.columns:
            df = df[[config['value_col']]].rename(columns={config['value_col']: config['rename']})
        else:
            df = df.rename(columns={df.columns[0]: config['rename']})
        return df
    except Exception as e:
        print(f"Erro ao carregar {file_path}: {str(e)}")
        return pd.DataFrame()



def load_all_data():
    dfs = {}
    for file_name, config in file_config.items():
        file_path = os.path.join(base_dir, file_name)
        if os.path.exists(file_path):
            df = load_single_file(file_path, config)
            if not df.empty:
                dfs[config['rename']] = df
                print(f"Carregado: {file_name} | Período: {df.index.min().date()} a {df.index.max().date()}")
    return dfs


# 4. Processamento e merge
def merge_and_resample(dfs):
    start_date = min([df.index.min() for df in dfs.values() if not df.empty])
    end_date = max([df.index.max() for df in dfs.values() if not df.empty])
    full_index = pd.date_range(start=start_date, end=end_date, freq='D')

    merged_df = pd.DataFrame(index=full_index)

    for name, df in dfs.items():
        if df.empty:
            continue

        # Reindexar com índice completo
        df_reindexed = df.reindex(full_index)

        # Estratégia de preenchimento por tipo
        if 'cpi' in name or 'inflation' in name:
            # CPI e inflação geralmente são mensais
            merged_df[name] = df_reindexed.ffill()
        elif 'gdp' in name:
            # PIB pode ser trimestral — interpolação mais suave
            merged_df[name] = df_reindexed.interpolate(method='quadratic')
        elif 'interest' in name or 'rate' in name:
            # Taxas — geralmente seguem um padrão constante por período
            merged_df[name] = df_reindexed.ffill()
        else:
            # Outros dados (ex: ações, câmbio) — interpolação linear
            merged_df[name] = df_reindexed.interpolate(method='linear')

    return merged_df


# 5. Pré-processamento avançado
def advanced_preprocessing(df):
    # Preenchimento de valores faltantes
    for col in df.columns:
        if df[col].isna().any():
            df[col] = df[col].interpolate(method='time' if 'rate' in col else 'linear')

    # Tratamento de outliers
    for col in df.select_dtypes(include=[np.number]).columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        df[col] = np.where((df[col] < (q1 - 1.5 * iqr)) | (df[col] > (q3 + 1.5 * iqr)),
                           df[col].median(), df[col])

    # Features temporais
    df['day_of_week'] = df.index.dayofweek
    df['month'] = df.index.month
    df['quarter'] = df.index.quarter

    return df


# 6. Salvamento e visualização
def save_data(df, output_dir):
    # CSV principal
    main_path = os.path.join(output_dir, 'dados_com_NaN.csv')
    df.to_csv(main_path)
    print(f"\nDados principais salvos em: {main_path}")

    # CSV para machine learning
    ml_path = os.path.join(output_dir, 'dados_ml_prontos.csv')
    df.reset_index().to_csv(ml_path, index=False)
    print(f"Dados para ML salvos em: {ml_path}")


def plot_correlations(df, output_dir):
    plt.figure(figsize=(12, 8))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap='coolwarm')
    plot_path = os.path.join(output_dir, 'correlacoes.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"Gráfico de correlações salvo em: {plot_path}")


# 7. Execução principal
if __name__ == '__main__':
    print("1. Carregando arquivos...")
    data_dfs = load_all_data()

    print("\n2. Unindo dados_macro...")
    combined_data = merge_and_resample(data_dfs)

    print("\n3. Pré-processamento avançado...")
    processed_data = advanced_preprocessing(combined_data)

    print("\n4. Salvando resultados...")
    save_data(processed_data, output_dir)
    plot_correlations(processed_data, output_dir)

    print("\nProcesso concluído com sucesso!")
    print("\nResumo estatístico:")
    print(processed_data.describe())