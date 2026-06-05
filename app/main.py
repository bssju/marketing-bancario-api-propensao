"""
API de propensao a adesao de deposito a prazo.

Coloca em producao o modelo do notebook, para os casos que pedem resposta
interativa (consultar a propensao de um ou de varios clientes sob demanda).
O uso principal do projeto e a inferencia em lote (ver inferencia_lote.py),
mas esta API atende quem precisa pontuar clientes em tempo real.

Endpoints:
  GET  /saude         estado da API e do modelo
  POST /prever        propensao de um unico cliente
  POST /prever-lote   propensao de varios clientes, ordenados por prioridade
  GET  /metricas      contadores de uso acumulados
  GET  /docs          documentacao interativa (gerada pelo FastAPI)
"""
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI

from app.auth import verificar_chave
from app.monitoring import obter_metricas, registrar_predicao
from app.predictor import preditor
from app.schemas import (Cliente, LoteEntrada, LoteSaida, PrevisaoIndividual,
                         Saude)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega o modelo uma unica vez, no startup da aplicacao."""
    preditor.carregar()
    yield
    # (nada a limpar no shutdown)


app = FastAPI(
    title="API de Propensao - Marketing Bancario",
    description="Estima a probabilidade de um cliente aderir ao deposito a prazo, "
                "para priorizar os contatos da campanha. Modelo: LightGBM "
                "(sem a variavel 'duration', por vazamento de dados).",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/saude", response_model=Saude, tags=["infra"])
def saude():
    """Verifica se a API esta no ar e o modelo carregado. Nao exige chave,
    para permitir health checks automatizados (orquestrador, balanceador)."""
    carregado = preditor.modelo is not None
    return Saude(
        status="ok" if carregado else "modelo_nao_carregado",
        modelo_carregado=carregado,
        origem_modelo=preditor.origem_modelo,
        versao_modelo=(preditor.metadata or {}).get("versao"),
    )


@app.post("/prever", response_model=PrevisaoIndividual, tags=["predicao"])
def prever(cliente: Cliente, _: str = Depends(verificar_chave)):
    """Propensao de um unico cliente, no threshold padrao de 0,5."""
    proba = preditor.prever([cliente.model_dump()])[0]
    registrar_predicao(1, [proba], threshold=0.5)
    return PrevisaoIndividual(
        probabilidade=proba,
        classe_prevista=int(proba >= 0.5),
    )


@app.post("/prever-lote", response_model=LoteSaida, tags=["predicao"])
def prever_lote(entrada: LoteEntrada, _: str = Depends(verificar_chave)):
    """Propensao de varios clientes de uma vez.

    Devolve a lista ORDENADA por probabilidade (do maior para o menor): e
    exatamente a fila de prioridade que a equipe usaria para decidir a ordem
    das ligacoes. O 'threshold' e ajustavel, refletindo a decisao de negocio
    discutida no notebook (capacidade da equipe define o ponto de operacao).
    """
    clientes = [c.model_dump() for c in entrada.clientes]
    probas = preditor.prever(clientes)
    registrar_predicao(len(clientes), probas, threshold=entrada.threshold)

    pontuados = [
        {"indice": i,
         "probabilidade": p,
         "classe_prevista": int(p >= entrada.threshold)}
        for i, p in enumerate(probas)
    ]
    pontuados.sort(key=lambda r: r["probabilidade"], reverse=True)

    return LoteSaida(
        total=len(pontuados),
        threshold_usado=entrada.threshold,
        previstos_positivos=sum(r["classe_prevista"] for r in pontuados),
        resultados=pontuados,
    )


@app.get("/metricas", tags=["infra"])
def metricas(_: str = Depends(verificar_chave)):
    """Contadores de uso acumulados desde o startup (base do monitoramento)."""
    return obter_metricas()
