# API de Propensão: o Modelo de Marketing Bancário em Produção

Coloca em produção o modelo de propensão do projeto de [análise e modelagem](https://github.com/bssju/marketing-bancario-notebook-propensao), que estima a probabilidade de um cliente aderir a um depósito a prazo para priorizar os contatos de uma campanha telefônica.

A entrega cobre os dois modos de uso discutidos no notebook: **inferência em lote** (o uso principal, para gerar periodicamente a fila de prioridade da equipe) e uma **API REST** (para consultas interativas, um cliente ou vários sob demanda).

## Acesso rápido

- **API no ar (documentação interativa):** https://marketing-bancario-api-propensao.onrender.com/docs
- **Notebook de análise e modelagem:** https://github.com/bssju/marketing-bancario-notebook-propensao

> A API está hospedada em um plano gratuito que hiberna após períodos de inatividade. A primeira chamada pode levar de 30 a 50 segundos para responder enquanto o serviço "acorda"; as seguintes são rápidas.

---

## O que esta API resolve

O modelo, sozinho, é um arquivo. Para gerar valor, ele precisa receber dados de clientes e devolver uma decisão de forma confiável e reproduzível. Esta API faz essa ponte, com três cuidados centrais:

- **Consistência treino/produção:** o pré-processamento aplicado aqui é idêntico ao do treino, eliminando o risco de *training-serving skew*.
- **Validação de entrada:** requisições malformadas são rejeitadas com mensagem clara, antes de chegar ao modelo.
- **Rastreabilidade:** cada previsão é registrada, base para o monitoramento de uso e de *drift*.

---

## Decisões de engenharia (e o porquê de cada uma)

**Pipeline completo em um único artefato.** O modelo salvo (`modelo_propensao_v1.pkl`) contém todo o pipeline: padronização, codificação e o LightGBM. Assim, produção aplica exatamente as mesmas transformações do treino. A única transformação feita fora do pipeline (a engenharia de atributos) é reproduzida de forma idêntica em `app/predictor.py`, usando os **cortes de idade salvos no treino** (em `modelo/metadata.json`). Esse detalhe importa: os cortes vêm dos quantis do treino, então precisam viajar junto com o modelo, não podem ser recalculados em produção.

**A variável `duration` não existe na API.** Como foi removida do modelo por vazamento de dados, o schema de entrada sequer a aceita. A API só pede dados disponíveis no momento da decisão.

**Validação de domínio com Pydantic.** Idade entre 18 e 120, dia entre 1 e 31, categorias restritas aos valores válidos do dataset. Entradas fora disso recebem erro 422 com explicação, em vez de gerar uma previsão silenciosamente errada.

**Autenticação por chave de API.** Mesmo uma API interna deve registrar quem a consome. A chave vem de variável de ambiente (`API_KEY`); o valor no código é apenas para desenvolvimento local.

**Threshold como parâmetro, não fixo.** No endpoint de lote, o limiar de decisão é ajustável na requisição. Isso reflete a conclusão do notebook: o ponto de operação é uma decisão de negócio (depende da capacidade da equipe), não um número fixo do modelo.

**Logging das previsões.** Cada chamada registra volume e distribuição das probabilidades em `predicoes.jsonl`. É o primeiro passo do monitoramento de *drift*: cruzando esses registros com os resultados reais das ligações, dá para detectar queda de desempenho ao longo do tempo.

**Carregamento flexível do modelo (joblib ou MLflow).** Por padrão, a API carrega o `.pkl` local. Se a variável `MLFLOW_MODEL_URI` estiver definida, carrega do MLflow Model Registry, coerente com o versionamento de experimentos do notebook. As duas vias produzem previsões idênticas.

---

## Endpoints

| Método | Rota | Descrição | Autenticação |
|---|---|---|---|
| `GET` | `/saude` | Estado da API e do modelo | Não |
| `POST` | `/prever` | Propensão de um cliente | Sim |
| `POST` | `/prever-lote` | Propensão de vários clientes, ordenados por prioridade | Sim |
| `GET` | `/metricas` | Contadores de uso acumulados | Sim |
| `GET` | `/docs` | Documentação interativa (gerada pelo FastAPI) | Não |

O endpoint de lote devolve a lista **ordenada por probabilidade**, que é exatamente a fila de prioridade que a equipe usaria para decidir a ordem das ligações.

---

## Como rodar

### Localmente

```bash
pip install -r requirements.txt

# (opcional) regerar o modelo a partir do dataset
python treinar_modelo.py

# subir a API
uvicorn app.main:app --reload
```

A documentação interativa fica em `http://localhost:8000/docs`. Um cliente de exemplo está em `exemplo_uso.py`.

### Com Docker

```bash
docker build -t api-propensao .
docker run -p 8000:8000 api-propensao
```

### Inferência em lote

```bash
# pontua um CSV de clientes e exporta a lista priorizada
python inferencia_lote.py clientes.csv lista_priorizada.csv

# apenas os 10% de maior prioridade
python inferencia_lote.py clientes.csv top10.csv --top 0.1
```

---

## Exemplo de requisição

```bash
curl -X POST http://localhost:8000/prever \
  -H "X-API-Key: chave-de-desenvolvimento-local" \
  -H "Content-Type: application/json" \
  -d '{"age": 35, "job": "management", "marital": "married",
       "education": "tertiary", "default": "no", "balance": 1500,
       "housing": "no", "loan": "no", "contact": "cellular",
       "day": 15, "month": "mar", "campaign": 1, "pdays": 90,
       "previous": 2, "poutcome": "success"}'
```

Resposta:

```json
{"probabilidade": 0.9554, "classe_prevista": 1}
```

---

## Notas de produção

Esta API é uma prova de conceito funcional, pronta para operar como serviço. Para um uso em larga escala, os passos naturais seriam: apontar o carregamento do modelo para o MLflow Model Registry centralizado; enviar os logs de previsão para um banco ou sistema de observabilidade; e adicionar o monitoramento de *drift* com retreino periódico, conforme detalhado no notebook do projeto. A análise de validação temporal mostrou que o comportamento dos clientes muda ao longo do tempo, então o retreino não é opcional, é parte do ciclo.

---

## Estrutura

```
api_propensao/
├── app/
│   ├── main.py           # endpoints FastAPI
│   ├── predictor.py      # carrega o modelo e replica a engenharia de atributos
│   ├── schemas.py        # contrato de entrada/saida (Pydantic)
│   ├── auth.py           # autenticacao por chave de API
│   └── monitoring.py     # logging das previsoes e contadores
├── modelo/
│   ├── modelo_propensao_v1.pkl   # pipeline completo serializado
│   └── metadata.json             # cortes de idade, schema, metricas
├── treinar_modelo.py     # regera o artefato a partir do dataset
├── inferencia_lote.py    # uso principal: pontuacao em lote
├── registrar_mlflow.py   # registra o modelo no MLflow Model Registry
├── exemplo_uso.py        # cliente de exemplo
├── Dockerfile
└── requirements.txt
```

---

## Tecnologias

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=flat&logo=pydantic&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02457A?style=flat)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat&logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker&logoColor=white)

---

*Juliana Burato, 2026*
