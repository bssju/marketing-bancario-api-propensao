"""
Autenticacao simples por chave de API.

Em producao, mesmo uma API interna deve ter ao menos uma barreira de acesso,
para registrar quem consome e evitar uso indevido. Aqui usamos uma chave no
header 'X-API-Key'. A chave real viria de uma variavel de ambiente ou de um
cofre de segredos (nunca no codigo); o valor default abaixo serve apenas para
desenvolvimento local.
"""
import os

from fastapi import Header, HTTPException, status

CHAVE_API = os.environ.get("API_KEY", "chave-de-desenvolvimento-local")


def verificar_chave(x_api_key: str | None = Header(
        default=None, description="Chave de acesso a API")):
    """Dependencia do FastAPI: rejeita a requisicao (401) se a chave estiver
    ausente ou for invalida. O header e opcional na assinatura para que a
    ausencia tambem caia em 401 (e nao em 422 de validacao)."""
    if x_api_key is None or x_api_key != CHAVE_API:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Chave de API invalida ou ausente.",
        )
    return x_api_key
