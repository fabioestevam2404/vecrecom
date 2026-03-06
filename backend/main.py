"""
VecRecom — Aplicação FastAPI

Endpoints:
  GET  /saude                            — probe de disponibilidade
  GET  /modelo/info                      — metadados do modelo
  POST /treinar                          — dispara pipeline de treinamento
  GET  /clientes                         — lista clientes (paginado)
  GET  /clientes/{id}/embedding          — vetor de embedding do cliente
  GET  /clientes/{id}/similares          — 100 clientes mais próximos (ANN)
  GET  /clientes/{id}/recomendar         — recomendações colaborativas de produtos
  GET  /produtos/{id}/similares          — produtos similares (ANN)
  GET  /produtos/buscar                  — busca por palavra-chave nas descrições
"""

import logging
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from servico_predicao import obter_predictor, VecRecomPredictor, CAMINHO_MODELO, CAMINHO_CHROMA
from pipeline_treinamento import CAMINHO_DADOS, carregar_e_limpar, codificar

log = logging.getLogger("api")

# ── Estado compartilhado ──────────────────────────────────────────────────────
_df_interacoes: Optional[pd.DataFrame] = None
_status_treinamento = {"em_execucao": False, "ultima_execucao": None, "ultimo_erro": None}


# ── Ciclo de vida da aplicação ────────────────────────────────────────────────
@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    global _df_interacoes
    try:
        predictor = obter_predictor()
        # Pré-carrega interações para filtragem colaborativa
        if CAMINHO_DADOS.exists():
            interacoes, _ = carregar_e_limpar(CAMINHO_DADOS)
            interacoes, *_ = codificar(interacoes)
            _df_interacoes = interacoes
            log.info(f"Interações carregadas: {len(_df_interacoes):,} linhas")
    except Exception as e:
        log.warning(f"Aviso na inicialização (modelo pode ainda não estar treinado): {e}")
    yield


# ── Aplicação ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="VecRecom API",
    description="Sistema de recomendação vetorial com TensorFlow + ChromaDB",
    version="1.0.0",
    lifespan=ciclo_de_vida,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Modelos de resposta (Pydantic) ────────────────────────────────────────────
class RecomendacaoProduto(BaseModel):
    id_produto:    str
    pontuacao:     float
    descricao:     str
    preco_medio:   float
    total_vendido: int

class ClienteSimilar(BaseModel):
    id_cliente:  str
    similaridade: float
    metadados:   dict

class RespostaRecomendacao(BaseModel):
    id_cliente:         str
    metodo:             str
    top_k_clientes:     Optional[int] = None
    recomendacoes:      list[RecomendacaoProduto]
    clientes_similares: list[ClienteSimilar]


# ── Auxiliares ────────────────────────────────────────────────────────────────
def _obter_predictor_seguro() -> VecRecomPredictor:
    try:
        return obter_predictor()
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Modelo não disponível. Execute POST /treinar primeiro.",
        )


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/saude")
def saude():
    """Probe de disponibilidade com status do treinamento."""
    return {"status": "ok", "treinamento": _status_treinamento}


@app.get("/modelo/info")
def info_modelo():
    """Retorna metadados do modelo: dimensão do embedding, vocabulário, data de treino."""
    predictor = _obter_predictor_seguro()
    return predictor.obter_info_modelo()


# ── Treinamento ───────────────────────────────────────────────────────────────
def _executar_treinamento():
    global _df_interacoes, _status_treinamento
    from pipeline_treinamento import executar_treinamento
    import traceback

    _status_treinamento["em_execucao"] = True
    _status_treinamento["ultimo_erro"] = None
    try:
        from datetime import datetime
        modelo, enc_cliente, enc_produto, interacoes = executar_treinamento()
        _df_interacoes = interacoes
        _status_treinamento["ultima_execucao"] = datetime.now().isoformat()
        log.info("Treinamento concluído com sucesso.")
    except Exception as e:
        _status_treinamento["ultimo_erro"] = str(e)
        log.error(f"Treinamento falhou: {traceback.format_exc()}")
    finally:
        _status_treinamento["em_execucao"] = False


@app.post("/treinar")
def disparar_treinamento(tarefas_fundo: BackgroundTasks):
    """Dispara o pipeline de treinamento em background. Acompanhe em GET /saude."""
    if _status_treinamento["em_execucao"]:
        raise HTTPException(status_code=409, detail="Treinamento já em andamento.")
    if not CAMINHO_DADOS.exists():
        raise HTTPException(
            status_code=400,
            detail=f"Dataset não encontrado em {CAMINHO_DADOS}. "
                   "Baixe em: kaggle datasets download mashlyn/online-retail-ii-uci",
        )
    tarefas_fundo.add_task(_executar_treinamento)
    return {"status": "treinamento_iniciado", "mensagem": "Acompanhe em GET /saude."}


# ── Clientes ──────────────────────────────────────────────────────────────────
@app.get("/clientes")
def listar_clientes(
    pagina: int = Query(1, ge=1),
    tamanho: int = Query(50, ge=1, le=500),
):
    """Lista clientes paginados do vocabulário do modelo."""
    predictor = _obter_predictor_seguro()
    ids = predictor.ids_clientes
    inicio = (pagina - 1) * tamanho
    fim    = inicio + tamanho
    return {
        "total":    len(ids),
        "pagina":   pagina,
        "tamanho":  tamanho,
        "clientes": ids[inicio:fim],
    }


@app.get("/clientes/{id_cliente}/embedding")
def embedding_cliente(id_cliente: str):
    """
    Retorna o vetor de embedding normalizado L2 para um cliente
    gerado via torre_cliente.predict([idx]).
    """
    predictor = _obter_predictor_seguro()
    vec = predictor.embutir_cliente(id_cliente)
    if vec is None:
        raise HTTPException(404, detail=f"Cliente {id_cliente!r} não está no vocabulário do modelo.")
    return {
        "id_cliente":   id_cliente,
        "dim_embedding": len(vec),
        "vetor":        vec.tolist(),
    }


@app.get("/clientes/{id_cliente}/similares")
def clientes_similares(
    id_cliente: str,
    top_k: int = Query(100, ge=1, le=500),
):
    """
    Encontra os top_k clientes mais similares usando:
      1. model.predict() para gerar embedding do cliente
      2. Consulta ANN cosseno no ChromaDB para recuperar vizinhos
    """
    predictor = _obter_predictor_seguro()
    similares = predictor.encontrar_clientes_similares(id_cliente, top_k=top_k)
    if not similares and id_cliente not in predictor.cliente_id2idx:
        raise HTTPException(404, detail=f"Cliente {id_cliente!r} não encontrado.")
    return {
        "id_cliente":          id_cliente,
        "total_encontrado":    len(similares),
        "top_k_solicitado":    top_k,
        "clientes_similares":  similares,
    }


@app.get("/clientes/{id_cliente}/recomendar", response_model=RespostaRecomendacao)
def recomendar(
    id_cliente: str,
    top_k_clientes: int = Query(100, ge=10, le=500),
    top_n_produtos:  int = Query(10,  ge=1,  le=50),
):
    """
    Pipeline completo de filtragem colaborativa:
      1. Embute cliente via model.predict()
      2. Recupera top_k_clientes vizinhos mais próximos (ChromaDB ANN)
      3. Pontua produtos do histórico dos vizinhos
      4. Retorna top_n_produtos não comprados pelo cliente alvo
    """
    predictor = _obter_predictor_seguro()
    resultado = predictor.recomendar_para_cliente(
        id_cliente=id_cliente,
        top_k_clientes=top_k_clientes,
        top_n_produtos=top_n_produtos,
        df_interacoes=_df_interacoes,
    )
    if not resultado["recomendacoes"] and id_cliente not in predictor.cliente_id2idx:
        raise HTTPException(404, detail=f"Cliente {id_cliente!r} não encontrado.")
    return resultado


# ── Produtos ──────────────────────────────────────────────────────────────────
@app.get("/produtos/{id_produto}/similares")
def produtos_similares(
    id_produto: str,
    top_n: int = Query(10, ge=1, le=50),
):
    """Encontra produtos similares via ANN no espaço de embeddings de produtos."""
    predictor = _obter_predictor_seguro()
    similares = predictor.encontrar_produtos_similares(id_produto, top_n=top_n)
    if not similares and id_produto not in predictor.produto_id2idx:
        raise HTTPException(404, detail=f"Produto {id_produto!r} não encontrado.")
    return {
        "id_produto":        id_produto,
        "produtos_similares": similares,
    }


@app.get("/produtos/buscar")
def buscar_produtos(
    q: str = Query(..., min_length=2, description="Busca por palavra-chave nas descrições"),
    top_n: int = Query(10, ge=1, le=50),
):
    """Busca textual em descrições de produtos indexadas no ChromaDB."""
    predictor = _obter_predictor_seguro()
    resultados = predictor.col_produtos.get(
        where_document={"$contains": q.upper()},
        limit=top_n,
        include=["metadatas"],
    )
    itens = []
    for pid, meta in zip(resultados["ids"], resultados["metadatas"]):
        itens.append({
            "id_produto":    pid,
            "descricao":     meta.get("descricao", ""),
            "preco_medio":   meta.get("preco_medio", 0.0),
            "total_vendido": meta.get("total_vendido", 0),
        })
    return {"consulta": q, "resultados": itens}


# ── Ponto de entrada ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False, workers=1)
