# VecRecom 🔮
### Sistema de Recomendação Vetorial — Pronto para Produção

Modelo Two-Tower TensorFlow + Banco vetorial ChromaDB  
Dataset: **Online Retail II (UCI/Kaggle)** · Transações de e-commerce britânico

---

## Visão Geral da Arquitetura

```
Dataset Kaggle
     │
     ▼
pipeline_treinamento.py
  ├─ Pré-processamento (filtro IQR, log-receita, LabelEncoder)
  ├─ Modelo Two-Tower TensorFlow (Torre do Cliente + Torre do Produto)
  │    └─ Loss contrastiva in-batch (softmax / temperatura)
  ├─ model.predict() → embeddings normalizados L2
  └─ ChromaDB upsert (coleção clientes + coleção produtos)
         │
         ▼
servico_predicao.py
  ├─ torre_cliente.predict([idx_cliente]) → float32[64]
  ├─ chroma.query(vec, n_results=100)     → 100 clientes mais próximos
  ├─ Agrega produtos dos vizinhos         → pontuação colaborativa
  └─ Retorna recomendações ranqueadas
         │
         ▼
FastAPI (main.py)              Dashboard React
  9 endpoints REST       ←→    Interface de Recomendações
```

---

## Início Rápido

### 1. Baixe o Dataset

```bash
# Opção A: Kaggle CLI
kaggle datasets download mashlyn/online-retail-ii-uci -p dados/
unzip dados/online-retail-ii-uci.zip -d dados/

# Opção B: Download manual
# https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci
# Salvar como: dados/online_retail_II.csv
```

### 2. Instale as dependências

```bash
pip install -r requirements.txt
```

### 3. Treine o modelo

```bash
cd backend
python pipeline_treinamento.py
```

Saída esperada:
```
2024-12-01 09:00:00 | INFO | Carregando dataset de ../dados/online_retail_II.csv
2024-12-01 09:00:05 | INFO | Dataset limpo: 187.423 interações | 4.338 clientes | 3.642 produtos
2024-12-01 09:00:05 | INFO | Treinando modelo Two-Tower por até 20 épocas …
Epoch 1/20 — loss: 6.4821 — val_loss: 5.9134
...
2024-12-01 09:04:32 | INFO | ✓ 4.338 embeddings de clientes → ChromaDB
2024-12-01 09:04:35 | INFO | ✓ 3.642 embeddings de produtos → ChromaDB
2024-12-01 09:04:35 | INFO | Treinamento concluído em 275s
```

### 4. Inicie a API

```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

  ### 5. Inicie o Dashboard

  ```bash
  cd frontend
  npm install
  npm run dev
  # Abra: http://localhost:5173
```

---

## Referência da API

| Método | Endpoint | Descrição |
|--------|----------|-----------|
| GET | `/saude` | Probe de disponibilidade + status do treinamento |
| GET | `/modelo/info` | Metadados do modelo e tamanhos do vocabulário |
| POST | `/treinar` | Dispara treinamento em background |
| GET | `/clientes` | Lista clientes (paginado) |
| GET | `/clientes/{id}/embedding` | Vetor bruto via `model.predict()` |
| GET | `/clientes/{id}/similares?top_k=100` | **100 clientes mais próximos via ANN no ChromaDB** |
| GET | `/clientes/{id}/recomendar?top_k_clientes=100&top_n_produtos=10` | **Pipeline completo de recomendação** |
| GET | `/produtos/{id}/similares` | Produtos similares via ANN |
| GET | `/produtos/buscar?q=vela` | Busca por palavra-chave |

### Exemplo: obter recomendações

```bash
curl "http://localhost:8000/clientes/12346/recomendar?top_k_clientes=100&top_n_produtos=10"
```

```json
{
  "id_cliente": "12346",
  "metodo": "filtragem_colaborativa_via_ann",
  "top_k_clientes": 100,
  "recomendacoes": [
    {
      "id_produto": "85123A",
      "pontuacao": 0.9421,
      "descricao": "SUPORTE VELA CORAÇÃO BRANCO",
      "preco_medio": 2.55,
      "total_vendido": 2168
    }
  ],
  "clientes_similares": [
    {
      "id_cliente": "15311",
      "similaridade": 0.9734,
      "metadados": {"total_produtos": 42, "receita_total": 3821.50, "total_compras": 18}
    }
  ]
}
```

---

## Como Funciona o model.predict()

```python
# 1. Obtém índice do cliente via LabelEncoder
idx_cliente = cliente_id2idx["12346"]          # ex: → 847

# 2. Inferência TF: torre_cliente.predict()
vec = torre_cliente.predict(
    np.array([idx_cliente], dtype=np.int32)    # shape (1,)
)                                               # → float32[1, 64]

# 3. Consulta ANN no ChromaDB (distância cosseno, índice HNSW)
resultados = col_clientes.query(
    query_embeddings=[vec[0].tolist()],
    n_results=100,
    include=["metadatas", "distances"],
)

# 4. Pontuação colaborativa
for id_vizinho, similaridade in zip(resultados["ids"][0], 1-resultados["distances"][0]):
    for id_produto, receita in compras_vizinhos[id_vizinho]:
        pontuacao_produtos[id_produto] += similaridade * log1p(receita)

# 5. Ordena, filtra já-comprados, retorna top-N
recomendacoes = sorted(pontuacao_produtos.items(), key=lambda x: -x[1])[:10]
```

---

## Alternativa pgvector

Descomente o serviço `pgvector` no `docker-compose.yml` e use `docker/inicializar_pgvector.sql`.

Equivalente SQL da consulta ANN do ChromaDB:
```sql
SELECT id_cliente, 1 - (vec <=> $1::vector) AS similaridade
FROM clientes_emb
WHERE id_cliente <> $2
ORDER BY vec <=> $1
LIMIT 100;
```

---

## Docker

```bash
docker compose up --build
```

API: http://localhost:8000  
Documentação: http://localhost:8000/docs

---

## Testes

```bash
pytest testes/ -v --tb=short
```

---

## Estrutura do Projeto

```
vecrecom/
├── backend/
│   ├── pipeline_treinamento.py  # Dados, modelo TF, ingestão no ChromaDB
│   ├── servico_predicao.py      # Classe VecRecomPredictor (model.predict + ANN)
│   └── main.py                  # Aplicação FastAPI (9 endpoints)
├── frontend/
│   └── src/App.jsx              # Dashboard React
├── testes/
│   └── test_pipeline.py         # Testes unitários e de integração (pytest)
├── dados/
│   ├── online_retail_II.csv     ← baixar do Kaggle
│   ├── chroma_db/               ← criado automaticamente após treino
│   └── modelo_salvo/            ← criado automaticamente após treino
├── docker/
│   ├── Dockerfile
│   └── inicializar_pgvector.sql  # Schema alternativo com pgvector
├── docker-compose.yml
└── requirements.txt
```
