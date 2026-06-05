"""
Carregamento do modelo e logica de predicao.

Ponto central de cuidado: a engenharia de atributos aplicada aqui e
IDENTICA a do treino (mesma funcao, mesmos cortes de idade vindos do
metadata.json). E o que evita o 'training-serving skew': se a API
transformasse os dados de forma diferente do treino, o modelo receberia
entradas em um espaco que nao reconhece e as previsoes degradariam em
silencio. Por isso o pipeline inteiro foi salvo num unico artefato e a
unica transformacao feita "por fora" dele (a engenharia de atributos) e
reproduzida exatamente, com os cortes de idade que foram salvos no treino.
"""
import json
import os

import joblib
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))
DIR_MODELO = os.path.join(os.path.dirname(AQUI), "modelo")
CAMINHO_MODELO = os.path.join(DIR_MODELO, "modelo_propensao_v1.pkl")
CAMINHO_META = os.path.join(DIR_MODELO, "metadata.json")

# Permite apontar para o MLflow Model Registry em producao, se desejado.
# Se a variavel de ambiente estiver definida, carrega de la; senao, do .pkl local.
MLFLOW_MODEL_URI = os.environ.get("MLFLOW_MODEL_URI")


class Preditor:
    """Encapsula o modelo carregado, os metadados e a logica de predicao."""

    def __init__(self):
        self.modelo = None
        self.metadata = None
        self.origem_modelo = None
        self.cortes_idade = None
        self.colunas_modelo = None

    def carregar(self):
        """Carrega o artefato e os metadados. Chamado uma vez, no startup."""
        with open(CAMINHO_META, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.cortes_idade = self.metadata["cortes_idade"]
        self.colunas_modelo = self.metadata["colunas_modelo"]

        if MLFLOW_MODEL_URI:
            # Caminho de producao: carrega do Model Registry do MLflow.
            import mlflow.sklearn
            self.modelo = mlflow.sklearn.load_model(MLFLOW_MODEL_URI)
            self.origem_modelo = f"mlflow:{MLFLOW_MODEL_URI}"
        else:
            # Caminho local/padrao: carrega o .pkl serializado.
            self.modelo = joblib.load(CAMINHO_MODELO)
            self.origem_modelo = "joblib:modelo_propensao_v1.pkl"

    def _engenharia_atributos(self, d: pd.DataFrame) -> pd.DataFrame:
        """Replica EXATAMENTE a engenharia de atributos do treino."""
        d = d.copy()
        d["contatado_antes"] = (d["pdays"] != -1).astype(int)
        d["pdays"] = d["pdays"].replace(-1, 0)
        d["faixa_idade"] = pd.cut(
            d["age"], bins=self.cortes_idade, include_lowest=True).astype(str)
        d["mes_x_poutcome"] = d["month"] + "_" + d["poutcome"]
        return d

    def prever(self, clientes: list[dict]) -> list[float]:
        """Recebe uma lista de clientes (dicts) e devolve a probabilidade
        de adesao de cada um (entre 0 e 1)."""
        df = pd.DataFrame(clientes)
        df = self._engenharia_atributos(df)
        X = df[self.colunas_modelo]
        proba = self.modelo.predict_proba(X)[:, 1]
        return [round(float(p), 4) for p in proba]


# Instancia unica, compartilhada pela aplicacao.
preditor = Preditor()
