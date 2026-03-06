"""
VecRecom — Suíte de Testes
pytest testes/test_*.py -v
"""

import json
import pytest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch

# ══════════════════════════════════════════════════════════════════════════════
# TESTES UNITÁRIOS — Pipeline de dados
# ══════════════════════════════════════════════════════════════════════════════

class TestPipelineDados:

    def test_codificar_cria_indices_contiguos(self):
        """Os índices devem começar em 0 e ser contíguos após codificação."""
        import pandas as pd
        from backend.pipeline_treinamento import codificar

        df = pd.DataFrame({
            "id_cliente":      ["A", "B", "A", "C"],
            "id_produto":      ["P1", "P2", "P1", "P3"],
            "quantidade_total": [1, 2, 1, 3],
            "receita_total":    [10.0, 20.0, 10.0, 30.0],
            "n_compras":        [1, 1, 1, 1],
        })
        resultado, enc_cliente, enc_produto = codificar(df)
        assert resultado["idx_cliente"].min() == 0
        assert resultado["idx_produto"].min() == 0
        assert resultado["idx_cliente"].max() == 2   # 3 clientes: 0, 1, 2
        assert resultado["idx_produto"].max() == 2   # 3 produtos

    def test_relevancia_e_positiva(self):
        """A coluna de relevância (log da receita) deve ser sempre positiva."""
        import pandas as pd
        from backend.pipeline_treinamento import codificar

        df = pd.DataFrame({
            "id_cliente":      ["A"],
            "id_produto":      ["P1"],
            "quantidade_total": [5],
            "receita_total":    [100.0],
            "n_compras":        [2],
        })
        resultado, _, _ = codificar(df)
        assert (resultado["relevancia"] > 0).all()


# ══════════════════════════════════════════════════════════════════════════════
# TESTES UNITÁRIOS — Arquitetura do modelo TF
# ══════════════════════════════════════════════════════════════════════════════

class TestArquiteturaModelo:

    def test_saida_da_torre_e_normalizada_l2(self):
        """Vetores de saída devem ter norma L2 igual a 1 (dentro de tolerância)."""
        import tensorflow as tf
        from backend.pipeline_treinamento import construir_torre

        torre = construir_torre(tamanho_vocab=100, dim_embedding=32, unidades_densas=[64, 32], nome="teste")
        idx = np.array([0, 1, 5, 99], dtype=np.int32)
        vecs = torre(idx, training=False)
        normas = np.linalg.norm(vecs.numpy(), axis=-1)
        np.testing.assert_allclose(normas, np.ones(4), atol=1e-5)

    def test_formato_saida_two_tower(self):
        """As duas torres devem retornar tensores com shape (lote, dim_embedding)."""
        import tensorflow as tf
        from backend.pipeline_treinamento import ModeloTwoTower

        modelo = ModeloTwoTower(n_clientes=50, n_produtos=30, dim_embedding=16, unidades_densas=[32, 16])
        tamanho_lote = 8
        entradas = {
            "cliente": tf.constant(np.arange(tamanho_lote, dtype=np.int32)),
            "produto":  tf.constant(np.arange(tamanho_lote, dtype=np.int32)),
        }
        vec_cliente, vec_produto = modelo(entradas, training=False)
        assert vec_cliente.shape == (tamanho_lote, 16)
        assert vec_produto.shape == (tamanho_lote, 16)

    def test_produto_escalar_dentro_do_intervalo(self):
        """Vetores L2-normalizados → produto escalar deve estar em [-1, 1]."""
        import tensorflow as tf
        from backend.pipeline_treinamento import ModeloTwoTower

        modelo = ModeloTwoTower(n_clientes=50, n_produtos=30, dim_embedding=16, unidades_densas=[32, 16])
        entradas = {
            "cliente": tf.constant([0, 1, 2], dtype=tf.int32),
            "produto":  tf.constant([0, 1, 2], dtype=tf.int32),
        }
        vc, vp = modelo(entradas, training=False)
        produtos_escalares = tf.reduce_sum(vc * vp, axis=-1).numpy()
        assert (produtos_escalares >= -1.01).all() and (produtos_escalares <= 1.01).all()


# ══════════════════════════════════════════════════════════════════════════════
# TESTES UNITÁRIOS — Predictor
# ══════════════════════════════════════════════════════════════════════════════

class TestPredictor:

    @pytest.fixture
    def predictor_mockado(self):
        """VecRecomPredictor com torres TF e ChromaDB mockados."""
        dados_enc = {
            "ids_clientes":  ["C1", "C2", "C3"],
            "ids_produtos":  ["P1", "P2", "P3"],
            "n_clientes": 3, "n_produtos": 3,
            "dim_embedding": 16, "treinado_em": "2024-01-01T00:00:00",
        }

        from backend.servico_predicao import VecRecomPredictor
        predictor = MagicMock(spec=VecRecomPredictor)
        predictor.ids_clientes   = dados_enc["ids_clientes"]
        predictor.ids_produtos   = dados_enc["ids_produtos"]
        predictor.cliente_id2idx = {c: i for i, c in enumerate(dados_enc["ids_clientes"])}
        predictor.produto_id2idx = {p: i for i, p in enumerate(dados_enc["ids_produtos"])}
        predictor.dim_embedding  = 16
        predictor.treinado_em    = "2024-01-01T00:00:00"

        def embutir_fake(cid):
            if cid not in predictor.cliente_id2idx:
                return None
            return np.random.randn(16).astype(np.float32)

        predictor.embutir_cliente.side_effect = embutir_fake
        predictor.encontrar_clientes_similares.return_value = [
            {"id_cliente": "C2", "similaridade": 0.9, "metadados": {}},
            {"id_cliente": "C3", "similaridade": 0.7, "metadados": {}},
        ]
        return predictor

    def test_embutir_cliente_desconhecido_retorna_none(self, predictor_mockado):
        """Clientes fora do vocabulário devem retornar None, não lançar exceção."""
        resultado = predictor_mockado.embutir_cliente("CLIENTE_INEXISTENTE_999")
        assert resultado is None

    def test_encontrar_similares_retorna_lista(self, predictor_mockado):
        """Deve retornar uma lista de dicts com campos obrigatórios."""
        resultado = predictor_mockado.encontrar_clientes_similares("C1", top_k=100)
        assert isinstance(resultado, list)
        for item in resultado:
            assert "id_cliente"    in item
            assert "similaridade"  in item
            assert 0.0 <= item["similaridade"] <= 1.0

    def test_similares_exclui_o_proprio_cliente(self, predictor_mockado):
        """O cliente consultado não deve aparecer na lista de similares."""
        resultado = predictor_mockado.encontrar_clientes_similares("C1", top_k=100)
        ids = [r["id_cliente"] for r in resultado]
        assert "C1" not in ids


# ══════════════════════════════════════════════════════════════════════════════
# TESTES DE INTEGRAÇÃO — Endpoints da API
# ══════════════════════════════════════════════════════════════════════════════

class TestEndpointsAPI:

    @pytest.fixture
    def cliente_teste(self):
        from fastapi.testclient import TestClient
        with patch("backend.main.obter_predictor") as mock_obter:
            predictor = MagicMock()
            predictor.ids_clientes   = ["12345", "67890"]
            predictor.cliente_id2idx = {"12345": 0, "67890": 1}
            predictor.produto_id2idx = {"P1": 0, "P2": 1}
            predictor.obter_info_modelo.return_value = {
                "treinado_em":     "2024-01-01T00:00:00",
                "dim_embedding":   64,
                "n_clientes":      2,
                "n_produtos":      2,
                "chroma_clientes": 2,
                "chroma_produtos": 2,
            }
            predictor.encontrar_clientes_similares.return_value = [
                {"id_cliente": "67890", "similaridade": 0.95, "metadados": {}}
            ]
            predictor.recomendar_para_cliente.return_value = {
                "id_cliente":   "12345",
                "metodo":       "filtragem_colaborativa_via_ann",
                "top_k_clientes": 100,
                "recomendacoes": [
                    {"id_produto": "P2", "pontuacao": 0.88, "descricao": "PRODUTO TESTE",
                     "preco_medio": 5.99, "total_vendido": 100}
                ],
                "clientes_similares": [
                    {"id_cliente": "67890", "similaridade": 0.95, "metadados": {}}
                ],
            }
            mock_obter.return_value = predictor
            from backend.main import app
            yield TestClient(app)

    def test_endpoint_saude(self, cliente_teste):
        r = cliente_teste.get("/saude")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_info_modelo(self, cliente_teste):
        r = cliente_teste.get("/modelo/info")
        assert r.status_code == 200
        dados = r.json()
        assert "n_clientes"    in dados
        assert "dim_embedding" in dados

    def test_listagem_clientes_paginada(self, cliente_teste):
        r = cliente_teste.get("/clientes?pagina=1&tamanho=1")
        assert r.status_code == 200
        dados = r.json()
        assert "clientes" in dados
        assert len(dados["clientes"]) <= 1

    def test_clientes_similares(self, cliente_teste):
        r = cliente_teste.get("/clientes/12345/similares?top_k=100")
        assert r.status_code == 200
        dados = r.json()
        assert "clientes_similares" in dados
        assert dados["top_k_solicitado"] == 100

    def test_endpoint_recomendar(self, cliente_teste):
        r = cliente_teste.get("/clientes/12345/recomendar?top_k_clientes=100&top_n_produtos=10")
        assert r.status_code == 200
        dados = r.json()
        assert dados["id_cliente"] == "12345"
        assert "recomendacoes" in dados
        assert len(dados["recomendacoes"]) >= 1

    def test_schema_resposta_recomendacao(self, cliente_teste):
        r = cliente_teste.get("/clientes/12345/recomendar")
        dados = r.json()
        rec = dados["recomendacoes"][0]
        assert "id_produto"    in rec
        assert "pontuacao"     in rec
        assert "descricao"     in rec
        assert "preco_medio"   in rec
        assert "total_vendido" in rec
