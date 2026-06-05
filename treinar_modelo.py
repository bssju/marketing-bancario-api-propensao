"""
Treino do modelo de propensao, replicando fielmente o notebook do projeto.

Este script reproduz as mesmas decisoes metodologicas do notebook:
  - split treino/teste estratificado feito antes de tudo;
  - remocao da variavel 'duration' (vazamento de dados);
  - engenharia de atributos com cortes de idade derivados do TREINO;
  - LightGBM com ponderacao de classes e hiperparametros do tuning;
  - serializacao do pipeline completo num unico artefato (.pkl).

Gera, em modelo/:
  - modelo_propensao_v1.pkl  (pipeline pre-processamento + modelo)
  - metadata.json            (cortes de idade, schema, metricas, versao)

Rode uma vez para (re)gerar o artefato:  python treinar_modelo.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Constantes (identicas as do notebook)
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20

NUM_COLS = ["age", "balance", "day", "campaign", "pdays", "previous"]
CAT_COLS = ["job", "marital", "education", "default",
            "housing", "loan", "contact", "month", "poutcome"]

# Hiperparametros vindos do tuning do notebook (melhor combinacao encontrada).
# Fixar aqui (em vez de re-tunar) torna o treino reprodutivel e rapido.
MELHORES_HIPERPARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.02,
    "num_leaves": 31,
    "max_depth": -1,
    "subsample": 1.0,
    "colsample_bytree": 0.8,
}

AQUI = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = next((p for p in ["bank-full.csv",
                              os.path.join(AQUI, "bank-full.csv"),
                              "/home/claude/bank-full.csv",
                              "/mnt/user-data/uploads/bank-full.csv"]
                  if os.path.exists(p)), "bank-full.csv")
DIR_MODELO = os.path.join(AQUI, "modelo")


def engenharia_atributos(d: pd.DataFrame, cortes_idade: list) -> pd.DataFrame:
    """Mesma funcao do notebook. Aplica os atributos derivados.
    Os cortes de idade vem de fora (calculados no treino)."""
    d = d.copy()
    d["contatado_antes"] = (d["pdays"] != -1).astype(int)
    d["pdays"] = d["pdays"].replace(-1, 0)
    d["faixa_idade"] = pd.cut(d["age"], bins=cortes_idade, include_lowest=True).astype(str)
    d["mes_x_poutcome"] = d["month"] + "_" + d["poutcome"]
    return d


def main():
    print(f"Lendo dados de: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, sep=";")
    df["y_bin"] = (df["y"] == "yes").astype(int)

    # 1. Split estratificado ANTES de qualquer decisao (anti-vazamento)
    df_train, df_test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df["y_bin"], random_state=RANDOM_STATE)

    # 2. Cortes de idade derivados dos quantis do TREINO
    q = df_train["age"].quantile([0.2, 0.4, 0.6, 0.8]).round().tolist()
    cortes_idade = [0] + q + [200]
    print(f"Cortes de idade (quantis do treino): {cortes_idade}")

    # 3. Engenharia de atributos
    train_fe = engenharia_atributos(df_train, cortes_idade)
    test_fe = engenharia_atributos(df_test, cortes_idade)

    num_cols_fe = NUM_COLS + ["contatado_antes"]
    cat_cols_fe = CAT_COLS + ["faixa_idade", "mes_x_poutcome"]
    colunas_modelo = cat_cols_fe + num_cols_fe

    X_train, y_train = train_fe[colunas_modelo], train_fe["y_bin"]
    X_test, y_test = test_fe[colunas_modelo], test_fe["y_bin"]

    # 4. Pipeline: pre-processamento + LightGBM ponderado
    scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
    preprocessador = ColumnTransformer([
        ("num", StandardScaler(), num_cols_fe),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols_fe),
    ])
    modelo = Pipeline([
        ("pre", preprocessador),
        ("clf", LGBMClassifier(scale_pos_weight=scale_pos,
                               random_state=RANDOM_STATE, verbose=-1,
                               **MELHORES_HIPERPARAMS)),
    ])

    print("Treinando o modelo...")
    modelo.fit(X_train, y_train)

    # 5. Avaliacao no teste
    proba = modelo.predict_proba(X_test)[:, 1]
    metricas = {
        "auc_roc": round(float(roc_auc_score(y_test, proba)), 4),
        "auc_pr": round(float(average_precision_score(y_test, proba)), 4),
        "f1": round(float(f1_score(y_test, (proba >= 0.5).astype(int))), 4),
    }
    print(f"Desempenho no teste: {metricas}")

    # 6. Serializacao do artefato (pipeline inteiro)
    os.makedirs(DIR_MODELO, exist_ok=True)
    caminho_pkl = os.path.join(DIR_MODELO, "modelo_propensao_v1.pkl")
    joblib.dump(modelo, caminho_pkl)
    print(f"Modelo salvo em: {caminho_pkl}")

    # 7. Metadados: cortes de idade (necessarios para a engenharia na API),
    #    schema de entrada e metricas.
    metadata = {
        "versao": "v1",
        "modelo": "LightGBM",
        "random_state": RANDOM_STATE,
        "cortes_idade": cortes_idade,
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "colunas_modelo": colunas_modelo,
        "hiperparametros": MELHORES_HIPERPARAMS,
        "metricas_teste": metricas,
        "observacao": "Variavel 'duration' removida por vazamento de dados.",
    }
    caminho_meta = os.path.join(DIR_MODELO, "metadata.json")
    with open(caminho_meta, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"Metadados salvos em: {caminho_meta}")

    # 8. Verificacao de reload
    recarregado = joblib.load(caminho_pkl)
    proba2 = recarregado.predict_proba(X_test)[:, 1]
    print(f"Reload OK - previsoes identicas: {np.allclose(proba, proba2)}")


if __name__ == "__main__":
    main()
