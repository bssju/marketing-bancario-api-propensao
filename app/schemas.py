"""
Schemas de entrada e saida da API (Pydantic).

Definir o contrato de forma explicita traz duas vantagens em producao:
  - validacao automatica: requisicoes malformadas sao rejeitadas com
    mensagem clara (erro 422), antes de chegar ao modelo;
  - documentacao automatica: o FastAPI gera a pagina /docs a partir daqui.

Note que 'duration' NAO faz parte do schema de entrada: ela foi removida
por vazamento de dados, entao a API sequer a aceita.
"""
from typing import Literal

from pydantic import BaseModel, Field

# Valores categoricos validos (conforme o dataset Bank Marketing).
Job = Literal["admin.", "blue-collar", "entrepreneur", "housemaid",
              "management", "retired", "self-employed", "services",
              "student", "technician", "unemployed", "unknown"]
Marital = Literal["married", "single", "divorced", "unknown"]
Education = Literal["primary", "secondary", "tertiary", "unknown"]
SimNao = Literal["yes", "no"]
Contact = Literal["cellular", "telephone", "unknown"]
Month = Literal["jan", "feb", "mar", "apr", "may", "jun",
                "jul", "aug", "sep", "oct", "nov", "dec"]
Poutcome = Literal["success", "failure", "other", "unknown"]


class Cliente(BaseModel):
    """Dados de um cliente no momento da decisao (sem 'duration')."""
    age: int = Field(..., ge=18, le=120, description="Idade do cliente")
    job: Job
    marital: Marital
    education: Education
    default: SimNao = Field(..., description="Possui credito em atraso?")
    balance: int = Field(..., description="Saldo medio anual em euros")
    housing: SimNao = Field(..., description="Possui financiamento imobiliario?")
    loan: SimNao = Field(..., description="Possui emprestimo pessoal?")
    contact: Contact = Field(..., description="Canal do ultimo contato")
    day: int = Field(..., ge=1, le=31, description="Dia do mes do ultimo contato")
    month: Month = Field(..., description="Mes do ultimo contato")
    campaign: int = Field(..., ge=1, description="Contatos nesta campanha")
    pdays: int = Field(..., ge=-1, description="Dias desde o ultimo contato (-1 = nunca)")
    previous: int = Field(..., ge=0, description="Contatos antes desta campanha")
    poutcome: Poutcome = Field(..., description="Resultado da campanha anterior")

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 35, "job": "management", "marital": "married",
                "education": "tertiary", "default": "no", "balance": 1500,
                "housing": "no", "loan": "no", "contact": "cellular",
                "day": 15, "month": "mar", "campaign": 1, "pdays": 90,
                "previous": 2, "poutcome": "success",
            }
        }
    }


class PrevisaoIndividual(BaseModel):
    probabilidade: float = Field(..., description="Probabilidade de adesao (0 a 1)")
    classe_prevista: int = Field(..., description="1 = provavel adesao, 0 = nao")


class LoteEntrada(BaseModel):
    clientes: list[Cliente] = Field(..., min_length=1, max_length=10000)
    threshold: float = Field(
        0.5, ge=0.0, le=1.0,
        description="Limiar de decisao (ajustavel conforme a capacidade da equipe)")


class ClientePontuado(BaseModel):
    indice: int
    probabilidade: float
    classe_prevista: int


class LoteSaida(BaseModel):
    total: int
    threshold_usado: float
    previstos_positivos: int
    resultados: list[ClientePontuado] = Field(
        ..., description="Ordenados por probabilidade, do maior para o menor")


class Saude(BaseModel):
    status: str
    modelo_carregado: bool
    origem_modelo: str | None = None
    versao_modelo: str | None = None
