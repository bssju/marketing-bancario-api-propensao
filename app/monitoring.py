"""
Monitoramento basico das previsoes.

Em producao, registrar as previsoes e o primeiro passo para o monitoramento
discutido no notebook (Secao 10): acompanhar volume de uso, distribuicao das
probabilidades e, ao cruzar com os resultados reais das ligacoes, detectar
queda de desempenho e 'concept drift'.

Aqui o registro e feito em um arquivo JSONL (uma linha JSON por evento), que e
simples e suficiente para demonstracao. Em producao, isso normalmente iria
para um banco de dados ou um sistema de observabilidade.
"""
import json
import os
from datetime import datetime, timezone

AQUI = os.path.dirname(os.path.abspath(__file__))
CAMINHO_LOG = os.environ.get(
    "PREDICTION_LOG", os.path.join(os.path.dirname(AQUI), "predicoes.jsonl"))

# Contadores simples em memoria, expostos em /metricas.
_contadores = {"total_requisicoes": 0, "total_clientes_pontuados": 0}


def registrar_predicao(n_clientes: int, probabilidades: list[float], threshold: float):
    """Grava um evento de predicao no log e atualiza os contadores."""
    _contadores["total_requisicoes"] += 1
    _contadores["total_clientes_pontuados"] += n_clientes

    evento = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_clientes": n_clientes,
        "threshold": threshold,
        "prob_media": round(sum(probabilidades) / len(probabilidades), 4) if probabilidades else None,
        "prob_min": round(min(probabilidades), 4) if probabilidades else None,
        "prob_max": round(max(probabilidades), 4) if probabilidades else None,
    }
    try:
        with open(CAMINHO_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(evento, ensure_ascii=False) + "\n")
    except OSError:
        # Falha de log nao deve derrubar a predicao; apenas seguimos.
        pass


def obter_metricas() -> dict:
    """Devolve os contadores acumulados desde o startup."""
    return dict(_contadores)
