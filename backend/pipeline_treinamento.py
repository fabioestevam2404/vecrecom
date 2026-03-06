"""
VecRecom — Sistema de Recomendação Vetorial
Pipeline de Treinamento: Rede Neural Two-Tower + ChromaDB

Dataset: Online Retail II (UCI/Kaggle)
https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci

Arquitetura:
  - Torre do Cliente : lookup de embedding → camadas densas → vetor normalizado L2
  - Torre do Produto : lookup de embedding → camadas densas → vetor normalizado L2
  - Treinamento      : similaridade por produto escalar com negativos in-batch
  - Armazenamento    : embeddings persistidos em coleções do ChromaDB
"""

import os
import json
import logging
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
from datetime import datetime
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import chromadb
from chromadb.config import Settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("pipeline_treinamento")

# ─── Configurações ────────────────────────────────────────────────────────────
CAMINHO_DADOS        = Path("../dados/online_retail_II.csv")
CAMINHO_CHROMA       = Path("../dados/chroma_db")
CAMINHO_MODELO       = Path("../dados/modelo_salvo")
DIM_EMBEDDING        = 64
UNIDADES_DENSAS      = [128, 64]
TAMANHO_LOTE         = 1024
EPOCAS               = 20
TAXA_APRENDIZADO     = 1e-3
MIN_INTERACOES       = 5        # filtra usuários/itens com poucas interações
TEMPERATURA          = 0.07     # temperatura da softmax para loss contrastiva
# ─────────────────────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════════════
# 1.  CARREGAMENTO E PRÉ-PROCESSAMENTO DOS DADOS
# ══════════════════════════════════════════════════════════════════════════════

def carregar_e_limpar(caminho: Path) -> pd.DataFrame:
    """Carrega o CSV Online Retail II e retorna tabela de interações limpa."""
    log.info(f"Carregando dataset de {caminho}")
    df = pd.read_csv(caminho, encoding="ISO-8859-1", low_memory=False)

    # Padroniza nomes das colunas (compatível com ambas as versões UCI)
    df.columns = [c.strip() for c in df.columns]
    mapa_colunas = {
        "Invoice": "nota_fiscal", "StockCode": "id_produto",
        "Description": "descricao", "Quantity": "quantidade",
        "InvoiceDate": "data", "Price": "preco",
        "Customer ID": "id_cliente", "CustomerID": "id_cliente",
        "Country": "pais",
    }
    df = df.rename(columns={k: v for k, v in mapa_colunas.items() if k in df.columns})

    # Remove nulos e devoluções (notas começando com C = cancelamento)
    df = df.dropna(subset=["id_cliente", "id_produto"])
    df = df[~df["nota_fiscal"].astype(str).str.startswith("C")]
    df = df[df["quantidade"] > 0]
    df = df[df["preco"] > 0]

    df["id_cliente"] = df["id_cliente"].astype(int).astype(str)
    df["id_produto"] = df["id_produto"].astype(str).str.strip()

    # Feedback implícito: receita total por par (cliente, produto)
    df["receita"] = df["quantidade"] * df["preco"]
    interacoes = (
        df.groupby(["id_cliente", "id_produto"])
          .agg(
              quantidade_total=("quantidade", "sum"),
              receita_total=("receita", "sum"),
              n_compras=("nota_fiscal", "nunique"),
          )
          .reset_index()
    )

    # Filtra clientes e produtos com poucas interações
    contagem_clientes = interacoes["id_cliente"].value_counts()
    contagem_produtos = interacoes["id_produto"].value_counts()
    interacoes = interacoes[
        interacoes["id_cliente"].isin(contagem_clientes[contagem_clientes >= MIN_INTERACOES].index) &
        interacoes["id_produto"].isin(contagem_produtos[contagem_produtos >= MIN_INTERACOES].index)
    ]

    log.info(
        f"Dataset limpo: {len(interacoes):,} interações | "
        f"{interacoes['id_cliente'].nunique():,} clientes | "
        f"{interacoes['id_produto'].nunique():,} produtos"
    )
    return interacoes, df


def codificar(interacoes: pd.DataFrame):
    """Codifica IDs de clientes e produtos para índices inteiros contíguos."""
    enc_cliente = LabelEncoder().fit(interacoes["id_cliente"])
    enc_produto  = LabelEncoder().fit(interacoes["id_produto"])

    interacoes = interacoes.copy()
    interacoes["idx_cliente"] = enc_cliente.transform(interacoes["id_cliente"])
    interacoes["idx_produto"]  = enc_produto.transform(interacoes["id_produto"])

    # Relevância em escala logarítmica como sinal implícito de preferência
    interacoes["relevancia"] = np.log1p(interacoes["receita_total"])

    return interacoes, enc_cliente, enc_produto


# ══════════════════════════════════════════════════════════════════════════════
# 2.  MODELO TENSORFLOW TWO-TOWER
# ══════════════════════════════════════════════════════════════════════════════

def construir_torre(tamanho_vocab: int, dim_embedding: int, unidades_densas: list, nome: str) -> tf.keras.Model:
    """
    Torre única: Embedding → BatchNorm → pilha densa → normalização L2.
    A normalização L2 na saída garante que todos os vetores estejam
    na superfície de uma hiperesfera unitária, tornando a similaridade
    cosseno equivalente ao produto escalar.
    """
    entrada = tf.keras.Input(shape=(), dtype=tf.int32, name=f"{nome}_id")
    x = tf.keras.layers.Embedding(tamanho_vocab, dim_embedding, name=f"{nome}_emb")(entrada)
    x = tf.keras.layers.BatchNormalization()(x)
    for unidades in unidades_densas:
        x = tf.keras.layers.Dense(unidades, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(dim_embedding, activation=None)(x)
    x = tf.keras.layers.UnitNormalization(axis=-1, name=f"{nome}_norm_l2")(x)
    return tf.keras.Model(inputs=entrada, outputs=x, name=f"torre_{nome}")


class ModeloTwoTower(tf.keras.Model):
    """
    Modelo de recuperação Two-Tower.

    Loss: softmax contrastiva in-batch (produto escalar / temperatura).
    Cada amostra no lote serve simultaneamente como par positivo para si
    e como negativo para todas as outras amostras — técnica eficiente
    usada por grandes sistemas de recomendação (YouTube, Pinterest).
    """
    def __init__(self, n_clientes, n_produtos, dim_embedding, unidades_densas, **kwargs):
        super().__init__(**kwargs)
        self.n_clientes     = n_clientes
        self.n_produtos     = n_produtos
        self.dim_embedding  = dim_embedding
        self.unidades_densas = unidades_densas
        self.torre_cliente = construir_torre(n_clientes, dim_embedding, unidades_densas, "cliente")
        self.torre_produto  = construir_torre(n_produtos,  dim_embedding, unidades_densas, "produto")
        self.temperatura    = TEMPERATURA
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")

    def get_config(self):
        config = super().get_config()
        config.update({
            "n_clientes":      self.n_clientes,
            "n_produtos":      self.n_produtos,
            "dim_embedding":   self.dim_embedding,
            "unidades_densas": self.unidades_densas,
        })
        return config

    @property
    def metrics(self):
        return [self.loss_tracker]

    def call(self, entradas, training=False):
        vec_cliente = self.torre_cliente(entradas["cliente"], training=training)
        vec_produto  = self.torre_produto(entradas["produto"],  training=training)
        return vec_cliente, vec_produto

    def _calcular_loss(self, entradas, training):
        vec_cliente, vec_produto = self(entradas, training=training)
        logits = tf.matmul(vec_cliente, vec_produto, transpose_b=True) / self.temperatura
        rotulos = tf.eye(tf.shape(logits)[0])
        return tf.reduce_mean(
            tf.nn.softmax_cross_entropy_with_logits(labels=rotulos, logits=logits)
        )

    def train_step(self, dados):
        entradas, relevancia = dados
        with tf.GradientTape() as fita:
            loss = self._calcular_loss(entradas, training=True)
        gradientes = fita.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradientes, self.trainable_variables))
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}

    def test_step(self, dados):
        entradas, relevancia = dados
        loss = self._calcular_loss(entradas, training=False)
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}


def construir_dataset_tf(interacoes: pd.DataFrame, tamanho_lote: int, embaralhar: bool):
    """Constrói pipeline de dados otimizado com tf.data."""
    ds = tf.data.Dataset.from_tensor_slices({
        "entradas": {
            "cliente": interacoes["idx_cliente"].values.astype(np.int32),
            "produto":  interacoes["idx_produto"].values.astype(np.int32),
        },
        "relevancia": interacoes["relevancia"].values.astype(np.float32),
    })
    if embaralhar:
        ds = ds.shuffle(buffer_size=len(interacoes), reshuffle_each_iteration=True)
    ds = ds.batch(tamanho_lote).map(
        lambda x: (x["entradas"], x["relevancia"]),
        num_parallel_calls=tf.data.AUTOTUNE
    ).prefetch(tf.data.AUTOTUNE)
    return ds


# ══════════════════════════════════════════════════════════════════════════════
# 3.  INGESTÃO NO CHROMADB
# ══════════════════════════════════════════════════════════════════════════════

CHROMA_BATCH_SIZE = 5000


def obter_cliente_chroma(caminho: Path) -> chromadb.Client:
    caminho.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(caminho))


def _upsert_em_lotes(colecao, ids, embeddings, metadatas):
    """Faz upsert no ChromaDB respeitando o limite máximo por lote."""
    for inicio in range(0, len(ids), CHROMA_BATCH_SIZE):
        fim = inicio + CHROMA_BATCH_SIZE
        colecao.upsert(
            ids=ids[inicio:fim],
            embeddings=embeddings[inicio:fim],
            metadatas=metadatas[inicio:fim],
        )


def ingerir_embeddings(
    modelo: ModeloTwoTower,
    interacoes: pd.DataFrame,
    enc_cliente: LabelEncoder,
    enc_produto: LabelEncoder,
    df_bruto: pd.DataFrame,
    caminho_chroma: Path,
):
    """
    Gera embeddings via model.predict() e faz upsert no ChromaDB.

    Cada torre é executada separadamente sobre todos os IDs do vocabulário,
    produzindo vetores float32[64] normalizados L2 que são persistidos
    nas coleções 'clientes' e 'produtos' com índice HNSW (cosine).
    """
    cliente_chroma = obter_cliente_chroma(caminho_chroma)

    # ── Embeddings de clientes ────────────────────────────────────────────────
    log.info("Gerando embeddings de clientes …")
    ids_clientes  = enc_cliente.classes_                      # IDs originais (string)
    idxs_clientes = np.arange(len(ids_clientes), dtype=np.int32)

    # model.predict() via torre do cliente
    vecs_clientes = modelo.torre_cliente.predict(idxs_clientes, batch_size=512, verbose=0)
    vecs_clientes = vecs_clientes.astype(np.float32)

    # Metadados por cliente
    df_meta_clientes = (
        interacoes.groupby("id_cliente")
        .agg(
            total_produtos=("id_produto", "nunique"),
            receita_total=("receita_total", "sum"),
            total_compras=("n_compras", "sum"),
        )
        .reset_index()
    )
    meta_clientes = df_meta_clientes.set_index("id_cliente").to_dict("index")

    col_clientes = cliente_chroma.get_or_create_collection(
        name="clientes",
        metadata={"hnsw:space": "cosine"},
    )
    _upsert_em_lotes(
        col_clientes,
        ids=ids_clientes.tolist(),
        embeddings=vecs_clientes.tolist(),
        metadatas=[
            {
                "id_cliente":     cid,
                "total_produtos": int(meta_clientes.get(cid, {}).get("total_produtos", 0)),
                "receita_total":  float(meta_clientes.get(cid, {}).get("receita_total", 0.0)),
                "total_compras":  int(meta_clientes.get(cid, {}).get("total_compras", 0)),
            }
            for cid in ids_clientes
        ],
    )
    log.info(f"  ✓ {len(ids_clientes):,} embeddings de clientes → ChromaDB")

    # ── Embeddings de produtos ────────────────────────────────────────────────
    log.info("Gerando embeddings de produtos …")
    ids_produtos  = enc_produto.classes_
    idxs_produtos = np.arange(len(ids_produtos), dtype=np.int32)

    vecs_produtos = modelo.torre_produto.predict(idxs_produtos, batch_size=512, verbose=0)
    vecs_produtos = vecs_produtos.astype(np.float32)

    # Metadados de produtos a partir do dataframe bruto
    df_meta_produtos = (
        df_bruto.groupby("id_produto")
        .agg(
            descricao=("descricao", "first"),
            preco_medio=("preco", "mean"),
            total_vendido=("quantidade", "sum"),
        )
        .reset_index()
    )
    meta_produtos = df_meta_produtos.set_index("id_produto").to_dict("index")

    col_produtos = cliente_chroma.get_or_create_collection(
        name="produtos",
        metadata={"hnsw:space": "cosine"},
    )
    _upsert_em_lotes(
        col_produtos,
        ids=ids_produtos.tolist(),
        embeddings=vecs_produtos.tolist(),
        metadatas=[
            {
                "id_produto":    pid,
                "descricao":     str(meta_produtos.get(pid, {}).get("descricao", ""))[:200],
                "preco_medio":   round(float(meta_produtos.get(pid, {}).get("preco_medio", 0.0)), 2),
                "total_vendido": int(meta_produtos.get(pid, {}).get("total_vendido", 0)),
            }
            for pid in ids_produtos
        ],
    )
    log.info(f"  ✓ {len(ids_produtos):,} embeddings de produtos → ChromaDB")


# ══════════════════════════════════════════════════════════════════════════════
# 4.  ORQUESTRADOR PRINCIPAL DO TREINAMENTO
# ══════════════════════════════════════════════════════════════════════════════

def executar_treinamento():
    inicio = datetime.now()
    log.info("═" * 60)
    log.info("VecRecom — Pipeline de Treinamento")
    log.info("═" * 60)

    # 1. Carrega e pré-processa os dados
    interacoes, df_bruto = carregar_e_limpar(CAMINHO_DADOS)
    interacoes, enc_cliente, enc_produto = codificar(interacoes)

    n_clientes = len(enc_cliente.classes_)
    n_produtos  = len(enc_produto.classes_)
    log.info(f"Tamanho do vocabulário: {n_clientes:,} clientes | {n_produtos:,} produtos")

    # 2. Divisão treino/validação
    df_treino, df_val = train_test_split(interacoes, test_size=0.1, random_state=42)
    ds_treino = construir_dataset_tf(df_treino, TAMANHO_LOTE, embaralhar=True)
    ds_val    = construir_dataset_tf(df_val,    TAMANHO_LOTE, embaralhar=False)

    # 3. Constrói e compila o modelo
    modelo = ModeloTwoTower(n_clientes, n_produtos, DIM_EMBEDDING, UNIDADES_DENSAS)
    modelo.compile(optimizer=tf.keras.optimizers.Adam(TAXA_APRENDIZADO))

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_loss"),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, monitor="val_loss"),
        tf.keras.callbacks.ModelCheckpoint(
            str(CAMINHO_MODELO / "melhor_checkpoint.keras"),
            save_best_only=True, monitor="val_loss",
        ),
    ]

    log.info(f"Treinando modelo Two-Tower por até {EPOCAS} épocas …")
    historico = modelo.fit(
        ds_treino,
        validation_data=ds_val,
        epochs=EPOCAS,
        callbacks=callbacks,
        verbose=1,
    )

    # 4. Salva as torres TensorFlow
    CAMINHO_MODELO.mkdir(parents=True, exist_ok=True)
    modelo.torre_cliente.save(str(CAMINHO_MODELO / "torre_cliente.keras"))
    modelo.torre_produto.save(str(CAMINHO_MODELO  / "torre_produto.keras"))
    log.info(f"Modelos salvos em {CAMINHO_MODELO}")

    # 5. Salva mapeamento dos encoders
    dados_enc = {
        "ids_clientes":  enc_cliente.classes_.tolist(),
        "ids_produtos":  enc_produto.classes_.tolist(),
        "n_clientes":    n_clientes,
        "n_produtos":    n_produtos,
        "dim_embedding": DIM_EMBEDDING,
        "treinado_em":   datetime.now().isoformat(),
    }
    with open(CAMINHO_MODELO / "encoders.json", "w") as f:
        json.dump(dados_enc, f)

    # 6. Ingere embeddings no ChromaDB
    ingerir_embeddings(modelo, interacoes, enc_cliente, enc_produto, df_bruto, CAMINHO_CHROMA)

    tempo_decorrido = (datetime.now() - inicio).seconds
    log.info("═" * 60)
    log.info(f"Treinamento concluído em {tempo_decorrido}s")
    log.info(f"Loss treino  (final): {historico.history['loss'][-1]:.4f}")
    log.info(f"Loss validação (final): {historico.history['val_loss'][-1]:.4f}")
    log.info("═" * 60)

    return modelo, enc_cliente, enc_produto, interacoes


if __name__ == "__main__":
    executar_treinamento()
