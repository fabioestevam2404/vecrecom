"""
VecRecom — Serviço de Predição

Lógica central:
  1. Carrega as torres de cliente/produto do disco
  2. torre_cliente.predict([idx_cliente]) → vetor de embedding do cliente
  3. Consulta ChromaDB pelos 100 vetores de clientes mais próximos (similaridade cosseno)
  4. Agrega o histórico de compras desses clientes → recomendações de produtos ranqueadas
  5. Opcionalmente consulta a coleção de produtos para recuperação ANN direta
"""

import json
import logging
import numpy as np
from pathlib import Path
from typing import List, Optional
from functools import lru_cache

import tensorflow as tf
import chromadb

log = logging.getLogger("servico_predicao")

CAMINHO_MODELO  = Path("../dados/modelo_salvo")
CAMINHO_CHROMA  = Path("../dados/chroma_db")


# ══════════════════════════════════════════════════════════════════════════════
# SINGLETONS DO MODELO E DO BANCO  (carregados uma única vez na inicialização)
# ══════════════════════════════════════════════════════════════════════════════

class VecRecomPredictor:
    """
    Preditor pronto para produção.

    Uso:
        predictor = VecRecomPredictor()
        recs = predictor.recomendar_para_cliente("12345", top_k_clientes=100, top_n_produtos=10)
    """

    def __init__(self, caminho_modelo: Path = CAMINHO_MODELO, caminho_chroma: Path = CAMINHO_CHROMA):
        log.info("Inicializando VecRecomPredictor …")

        # Carrega as torres TensorFlow
        self.torre_cliente = tf.keras.models.load_model(str(caminho_modelo / "torre_cliente.keras"))
        self.torre_produto  = tf.keras.models.load_model(str(caminho_modelo / "torre_produto.keras"))
        log.info("  ✓ Torres TensorFlow carregadas")

        # Carrega encoders
        with open(caminho_modelo / "encoders.json") as f:
            enc = json.load(f)

        self.ids_clientes   = enc["ids_clientes"]          # list[str]
        self.ids_produtos   = enc["ids_produtos"]
        self.cliente_id2idx = {cid: i for i, cid in enumerate(self.ids_clientes)}
        self.produto_id2idx = {pid: i for i, pid in enumerate(self.ids_produtos)}
        self.dim_embedding  = enc["dim_embedding"]
        self.treinado_em    = enc.get("treinado_em", "desconhecido")
        log.info(f"  ✓ Encoders: {len(self.ids_clientes):,} clientes, {len(self.ids_produtos):,} produtos")

        # Cliente ChromaDB
        self.chroma      = chromadb.PersistentClient(path=str(caminho_chroma))
        self.col_clientes = self.chroma.get_collection("clientes")
        self.col_produtos = self.chroma.get_collection("produtos")
        log.info(f"  ✓ Coleções ChromaDB: "
                 f"clientes={self.col_clientes.count():,}, produtos={self.col_produtos.count():,}")

        log.info("VecRecomPredictor pronto.")

    # ── Core: gerar embedding de um cliente ──────────────────────────────────
    def embutir_cliente(self, id_cliente: str) -> Optional[np.ndarray]:
        """
        Executa model.predict() sobre um único índice de cliente.
        Retorna vetor float32 normalizado L2 de shape (dim_embedding,).
        """
        if id_cliente not in self.cliente_id2idx:
            log.warning(f"Cliente {id_cliente!r} não está no vocabulário do modelo.")
            return None
        idx = np.array([self.cliente_id2idx[id_cliente]], dtype=np.int32)
        vec = self.torre_cliente.predict(idx, verbose=0)   # shape (1, dim)
        return vec[0].astype(np.float32)

    def embutir_produto(self, id_produto: str) -> Optional[np.ndarray]:
        """Executa model.predict() sobre um único índice de produto."""
        if id_produto not in self.produto_id2idx:
            return None
        idx = np.array([self.produto_id2idx[id_produto]], dtype=np.int32)
        vec = self.torre_produto.predict(idx, verbose=0)
        return vec[0].astype(np.float32)

    # ── Clientes similares via ANN ────────────────────────────────────────────
    def encontrar_clientes_similares(
        self,
        id_cliente: str,
        top_k: int = 100,
        excluir_proprio: bool = True,
    ) -> List[dict]:
        """
        Embute `id_cliente` com TF model.predict(), depois consulta ChromaDB
        pelos top_k vetores de clientes mais próximos.

        Fluxo exato:
          1. torre_cliente.predict([idx]) → float32[64]
          2. col_clientes.query(vec, n_results=100) → vizinhos por distância cosseno
          3. Converte distância cosseno → similaridade: sim = 1 - dist

        Retorna lista de dicts com: id_cliente, similaridade, metadados.
        """
        vec = self.embutir_cliente(id_cliente)
        if vec is None:
            return []

        # Consulta ANN no ChromaDB — solicita top_k+1 para permitir exclusão do próprio
        resultados = self.col_clientes.query(
            query_embeddings=[vec.tolist()],
            n_results=top_k + (1 if excluir_proprio else 0),
            include=["metadatas", "distances"],
        )

        similares = []
        for cid, dist, meta in zip(
            resultados["ids"][0],
            resultados["distances"][0],
            resultados["metadatas"][0],
        ):
            if excluir_proprio and cid == id_cliente:
                continue
            similares.append({
                "id_cliente":   cid,
                "similaridade": round(1 - dist, 4),   # distância cosseno → similaridade
                "metadados":    meta,
            })

        return similares[:top_k]

    # ── Recomendações de produtos ─────────────────────────────────────────────
    def recomendar_para_cliente(
        self,
        id_cliente: str,
        top_k_clientes: int = 100,
        top_n_produtos: int = 10,
        df_interacoes=None,    # opcional: pandas df com (id_cliente, id_produto, receita_total)
    ) -> dict:
        """
        Pipeline completo de recomendação:
          1. Gera embedding do cliente via model.predict()
          2. Busca top_k_clientes vizinhos mais próximos no ChromaDB
          3. Recupera produtos comprados por esses vizinhos
          4. Pontua produtos por: similaridade_vizinho × log(receita_compra)
          5. Exclui produtos já comprados pelo cliente alvo
          6. Retorna top_n_produtos ranqueados

        Se df_interacoes for None, usa ANN direta no espaço de produtos como fallback.
        """
        # Passos 1–2: clientes similares
        clientes_similares = self.encontrar_clientes_similares(id_cliente, top_k=top_k_clientes)

        if not clientes_similares:
            return {
                "id_cliente":       id_cliente,
                "metodo":           "sem_clientes_similares",
                "recomendacoes":    [],
                "clientes_similares": [],
            }

        pontuacao_produtos: dict = {}

        if df_interacoes is not None:
            # Filtragem colaborativa: agrega compras dos vizinhos ponderadas pela similaridade
            ids_vizinhos = {sc["id_cliente"] for sc in clientes_similares}
            mapa_sim     = {sc["id_cliente"]: sc["similaridade"] for sc in clientes_similares}

            # Produtos já comprados pelo cliente alvo
            if id_cliente in df_interacoes["id_cliente"].values:
                ja_comprados = set(
                    df_interacoes.loc[
                        df_interacoes["id_cliente"] == id_cliente, "id_produto"
                    ]
                )
            else:
                ja_comprados = set()

            # Pontua produtos dos vizinhos
            interacoes_vizinhos = df_interacoes[
                df_interacoes["id_cliente"].isin(ids_vizinhos)
            ]
            for _, linha in interacoes_vizinhos.iterrows():
                pid = linha["id_produto"]
                if pid in ja_comprados:
                    continue
                sim    = mapa_sim.get(linha["id_cliente"], 0.0)
                receita = float(linha.get("receita_total", 1.0))
                pontuacao_produtos[pid] = pontuacao_produtos.get(pid, 0.0) + sim * np.log1p(receita)

        else:
            # Fallback: ANN diretamente no espaço de produtos a partir do embedding do cliente
            vec_cliente = self.embutir_cliente(id_cliente)
            if vec_cliente is not None:
                resultados = self.col_produtos.query(
                    query_embeddings=[vec_cliente.tolist()],
                    n_results=top_n_produtos,
                    include=["metadatas", "distances"],
                )
                recs = []
                for pid, dist, meta in zip(
                    resultados["ids"][0],
                    resultados["distances"][0],
                    resultados["metadatas"][0],
                ):
                    recs.append({
                        "id_produto":   pid,
                        "pontuacao":    round(1 - dist, 4),
                        "descricao":    meta.get("descricao", ""),
                        "preco_medio":  meta.get("preco_medio", 0.0),
                        "total_vendido": meta.get("total_vendido", 0),
                    })
                return {
                    "id_cliente":       id_cliente,
                    "metodo":           "ann_produtos_fallback",
                    "recomendacoes":    recs,
                    "clientes_similares": clientes_similares[:10],
                }

        # Ordena e enriquece as recomendações
        produtos_ordenados = sorted(pontuacao_produtos.items(), key=lambda x: x[1], reverse=True)

        # Busca metadados dos produtos no ChromaDB
        ids_top_produtos = [p[0] for p in produtos_ordenados[:top_n_produtos]]
        resultado_meta = self.col_produtos.get(ids=ids_top_produtos, include=["metadatas"])
        mapa_meta_produtos = {
            pid: meta
            for pid, meta in zip(resultado_meta["ids"], resultado_meta["metadatas"])
        }

        recomendacoes = []
        for pid, pontuacao in produtos_ordenados[:top_n_produtos]:
            meta = mapa_meta_produtos.get(pid, {})
            recomendacoes.append({
                "id_produto":    pid,
                "pontuacao":     round(pontuacao, 4),
                "descricao":     meta.get("descricao", ""),
                "preco_medio":   meta.get("preco_medio", 0.0),
                "total_vendido": meta.get("total_vendido", 0),
            })

        return {
            "id_cliente":         id_cliente,
            "metodo":             "filtragem_colaborativa_via_ann",
            "top_k_clientes":     top_k_clientes,
            "recomendacoes":      recomendacoes,
            "clientes_similares": clientes_similares[:20],   # top-20 para exibição
        }

    # ── Similaridade direta entre produtos ───────────────────────────────────
    def encontrar_produtos_similares(self, id_produto: str, top_n: int = 10) -> List[dict]:
        """Encontra produtos similares via ANN no espaço de embeddings de produtos."""
        vec = self.embutir_produto(id_produto)
        if vec is None:
            return []

        resultados = self.col_produtos.query(
            query_embeddings=[vec.tolist()],
            n_results=top_n + 1,
            include=["metadatas", "distances"],
        )
        similares = []
        for pid, dist, meta in zip(
            resultados["ids"][0],
            resultados["distances"][0],
            resultados["metadatas"][0],
        ):
            if pid == id_produto:
                continue
            similares.append({
                "id_produto":    pid,
                "similaridade":  round(1 - dist, 4),
                "descricao":     meta.get("descricao", ""),
                "preco_medio":   meta.get("preco_medio", 0.0),
                "total_vendido": meta.get("total_vendido", 0),
            })
        return similares[:top_n]

    # ── Informações do modelo ─────────────────────────────────────────────────
    def obter_info_modelo(self) -> dict:
        return {
            "treinado_em":      self.treinado_em,
            "dim_embedding":    self.dim_embedding,
            "n_clientes":       len(self.ids_clientes),
            "n_produtos":       len(self.ids_produtos),
            "chroma_clientes":  self.col_clientes.count(),
            "chroma_produtos":  self.col_produtos.count(),
        }


# ── Singleton de módulo (lazy) ────────────────────────────────────────────────
_predictor: Optional[VecRecomPredictor] = None

def obter_predictor() -> VecRecomPredictor:
    global _predictor
    if _predictor is None:
        _predictor = VecRecomPredictor()
    return _predictor
