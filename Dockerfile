# Imagem enxuta com Python 3.12
FROM python:3.12-slim

WORKDIR /app

# Dependencia de sistema do LightGBM (libgomp)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Instala as dependencias Python primeiro (melhor cache de camadas)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia a aplicacao e o artefato do modelo
COPY app/ ./app/
COPY modelo/ ./modelo/

# Porta padrao local. Em servicos de nuvem (ex.: Render), a porta vem na
# variavel de ambiente PORT, usada pelo comando de inicializacao abaixo.
EXPOSE 8000

# Sobe a API. ${PORT:-8000} usa a porta que a nuvem fornecer; se nao houver
# (rodando local pelo Docker), cai para 8000.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
