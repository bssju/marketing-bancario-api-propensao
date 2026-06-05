"""
Registro do modelo no MLflow Model Registry.

Coerencia com o notebook (Secao 10): o experimento e versionado com MLflow.
Este script registra o artefato treinado no Model Registry local, sob o nome
"propensao_assinatura". Em producao, a API poderia entao carregar o modelo
direto do registry, bastando definir a variavel de ambiente:

    export MLFLOW_MODEL_URI="models:/propensao_assinatura/Production"

(ver app/predictor.py: se essa variavel existir, o modelo e carregado do
MLflow em vez do .pkl local).

Uso:
    python registrar_mlflow.py
"""
import json
import os

import joblib
import mlflow
import mlflow.sklearn

AQUI = os.path.dirname(os.path.abspath(__file__))
DIR_MODELO = os.path.join(AQUI, "modelo")


def main():
    modelo = joblib.load(os.path.join(DIR_MODELO, "modelo_propensao_v1.pkl"))
    with open(os.path.join(DIR_MODELO, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)

    mlflow.set_experiment("propensao_assinatura_deposito")
    with mlflow.start_run(run_name="lightgbm_v1_sem_duration"):
        mlflow.log_params(meta["hiperparametros"])
        mlflow.log_metrics(meta["metricas_teste"])
        mlflow.set_tag("observacao", meta["observacao"])
        mlflow.sklearn.log_model(
            sk_model=modelo,
            artifact_path="modelo",
            registered_model_name="propensao_assinatura",
        )
    print("Modelo registrado no MLflow como 'propensao_assinatura'.")
    print("Para a API usar o registry, defina:")
    print('  export MLFLOW_MODEL_URI="models:/propensao_assinatura/Production"')


if __name__ == "__main__":
    main()
