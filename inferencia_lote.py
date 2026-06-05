"""
Inferencia em lote (batch): o uso principal de producao deste projeto.

Conforme discutido no notebook (Secao 10), a decisao de "para quem ligar" e
planejada, nao instantanea. Entao o fluxo natural e um job agendado (por
exemplo, semanal) que:
  1. le a base de clientes elegiveis (aqui, um CSV);
  2. pontua todos com o modelo;
  3. exporta a lista ORDENADA por probabilidade, que e a fila de prioridade
     entregue a equipe de campanha.

A API REST (app/main.py) cobre o caso interativo; este script cobre o lote.
Ambos usam o MESMO artefato e a MESMA engenharia de atributos, garantindo
consistencia entre os dois modos.

Uso:
  python inferencia_lote.py entrada.csv saida.csv
  python inferencia_lote.py entrada.csv saida.csv --top 0.1   (so os 10% melhores)
"""
import argparse
import sys

import pandas as pd

sys.path.insert(0, ".")
from app.predictor import preditor

COLUNAS_ENTRADA = ["age", "job", "marital", "education", "default", "balance",
                   "housing", "loan", "contact", "day", "month", "campaign",
                   "pdays", "previous", "poutcome"]


def main():
    ap = argparse.ArgumentParser(description="Pontuacao de clientes em lote.")
    ap.add_argument("entrada", help="CSV de clientes (separador ';')")
    ap.add_argument("saida", help="CSV de saida com a lista priorizada")
    ap.add_argument("--top", type=float, default=1.0,
                    help="Fracao do topo a exportar (ex: 0.1 = 10%% melhores). Padrao: tudo.")
    args = ap.parse_args()

    preditor.carregar()
    print(f"Modelo carregado de: {preditor.origem_modelo}")

    df = pd.read_csv(args.entrada, sep=";")
    faltando = [c for c in COLUNAS_ENTRADA if c not in df.columns]
    if faltando:
        sys.exit(f"Erro: faltam colunas na entrada: {faltando}")

    # Pontua todos os clientes
    probas = preditor.prever(df[COLUNAS_ENTRADA].to_dict(orient="records"))
    df["probabilidade"] = probas

    # Ordena por prioridade (maior probabilidade primeiro)
    df = df.sort_values("probabilidade", ascending=False).reset_index(drop=True)
    df["ranking"] = df.index + 1

    # Aplica o corte do topo, se pedido
    if args.top < 1.0:
        n = int(len(df) * args.top)
        df = df.head(n)
        print(f"Exportando o top {args.top:.0%}: {n} clientes de maior prioridade.")

    df.to_csv(args.saida, sep=";", index=False)
    print(f"Lista priorizada salva em: {args.saida} ({len(df)} clientes)")
    print(f"Probabilidade media no recorte: {df['probabilidade'].mean():.4f}")


if __name__ == "__main__":
    main()
