"""
Exemplo de uso da API (cliente em Python).

Sobe a API antes de rodar este script:
    uvicorn app.main:app --reload

Depois:
    python exemplo_uso.py
"""
import requests

URL = "http://localhost:8000"
HEADERS = {"X-API-Key": "chave-de-desenvolvimento-local"}

# 1. Saude
print("== Saude ==")
print(requests.get(f"{URL}/saude").json())

# 2. Previsao individual
cliente = {
    "age": 35, "job": "management", "marital": "married",
    "education": "tertiary", "default": "no", "balance": 1500,
    "housing": "no", "loan": "no", "contact": "cellular",
    "day": 15, "month": "mar", "campaign": 1, "pdays": 90,
    "previous": 2, "poutcome": "success",
}
print("\n== Previsao individual ==")
r = requests.post(f"{URL}/prever", json=cliente, headers=HEADERS)
print(r.json())

# 3. Previsao em lote, com threshold ajustado
lote = {
    "clientes": [
        cliente,
        {"age": 45, "job": "blue-collar", "marital": "married",
         "education": "primary", "default": "no", "balance": 100,
         "housing": "yes", "loan": "yes", "contact": "unknown",
         "day": 20, "month": "may", "campaign": 5, "pdays": -1,
         "previous": 0, "poutcome": "unknown"},
    ],
    "threshold": 0.3,
}
print("\n== Previsao em lote (ordenada por prioridade) ==")
r = requests.post(f"{URL}/prever-lote", json=lote, headers=HEADERS)
print(r.json())
