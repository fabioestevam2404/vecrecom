-- VecRecom — Schema pgvector (alternativa ao ChromaDB)
-- Execução: psql -U vecrecom -d vecrecom -f inicializar_pgvector.sql

CREATE EXTENSION IF NOT EXISTS vector;

-- Tabela de embeddings de clientes
CREATE TABLE IF NOT EXISTS clientes_emb (
    id_cliente      TEXT PRIMARY KEY,
    vec             vector(64),           -- deve corresponder a DIM_EMBEDDING em pipeline_treinamento.py
    total_produtos  INTEGER DEFAULT 0,
    receita_total   NUMERIC(12,2) DEFAULT 0,
    total_compras   INTEGER DEFAULT 0,
    atualizado_em   TIMESTAMPTZ DEFAULT NOW()
);

-- Tabela de embeddings de produtos
CREATE TABLE IF NOT EXISTS produtos_emb (
    id_produto    TEXT PRIMARY KEY,
    vec           vector(64),
    descricao     TEXT,
    preco_medio   NUMERIC(10,2) DEFAULT 0,
    total_vendido INTEGER DEFAULT 0,
    atualizado_em TIMESTAMPTZ DEFAULT NOW()
);

-- Índices HNSW para ANN rápida (requer pgvector >= 0.5)
-- HNSW (Hierarchical Navigable Small World) oferece O(log n) nas consultas
-- e é mais eficiente que IVFFlat para atualizações incrementais.
CREATE INDEX IF NOT EXISTS clientes_vec_hnsw
    ON clientes_emb USING hnsw (vec vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS produtos_vec_hnsw
    ON produtos_emb USING hnsw (vec vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Função: top-100 clientes similares
-- Uso: SELECT * FROM clientes_similares('12345', '[0.1, 0.2, ...]'::vector, 100);
CREATE OR REPLACE FUNCTION clientes_similares(
    id_alvo     TEXT,
    vec_alvo    vector,
    top_k       INTEGER DEFAULT 100
)
RETURNS TABLE(id_cliente TEXT, similaridade FLOAT, receita_total NUMERIC) AS $$
    SELECT
        c.id_cliente,
        1 - (c.vec <=> vec_alvo)  AS similaridade,
        c.receita_total
    FROM clientes_emb c
    WHERE c.id_cliente <> id_alvo
    ORDER BY c.vec <=> vec_alvo
    LIMIT top_k;
$$ LANGUAGE sql STABLE;

-- Função: top-N produtos similares
CREATE OR REPLACE FUNCTION produtos_similares(
    id_alvo  TEXT,
    vec_alvo vector,
    top_n    INTEGER DEFAULT 10
)
RETURNS TABLE(id_produto TEXT, similaridade FLOAT, descricao TEXT, preco_medio NUMERIC) AS $$
    SELECT
        p.id_produto,
        1 - (p.vec <=> vec_alvo)  AS similaridade,
        p.descricao,
        p.preco_medio
    FROM produtos_emb p
    WHERE p.id_produto <> id_alvo
    ORDER BY p.vec <=> vec_alvo
    LIMIT top_n;
$$ LANGUAGE sql STABLE;
