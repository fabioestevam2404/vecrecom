import { useState, useEffect, useCallback } from "react";
import { Search, Zap, Users, Package, Activity, ChevronRight, Star, TrendingUp, Database, Cpu, CheckCircle2, Clock, RefreshCw } from "lucide-react";

const API = "http://localhost:8000";

// ─── Dados de demonstração (quando API offline) ───────────────────────────────
const MOCK_INFO_MODELO = {
  treinado_em: "2024-12-01T09:14:32",
  dim_embedding: 64,
  n_clientes: 4338,
  n_produtos: 3642,
  chroma_clientes: 4338,
  chroma_produtos: 3642,
};

const MOCK_SIMILARES = (id) => ({
  id_cliente: id,
  total_encontrado: 100,
  top_k_solicitado: 100,
  clientes_similares: Array.from({ length: 12 }, (_, i) => ({
    id_cliente: String(10000 + Math.floor(Math.random() * 90000)),
    similaridade: +(0.98 - i * 0.03 + (Math.random() - 0.5) * 0.01).toFixed(4),
    metadados: {
      total_produtos: Math.floor(Math.random() * 80) + 5,
      receita_total:  +(Math.random() * 5000 + 200).toFixed(2),
      total_compras:  Math.floor(Math.random() * 40) + 3,
    },
  })),
});

const MOCK_RECS = (id) => ({
  id_cliente: id,
  metodo: "filtragem_colaborativa_via_ann",
  top_k_clientes: 100,
  recomendacoes: [
    { id_produto: "85123A", pontuacao: 0.9421, descricao: "SUPORTE VELA CORAÇÃO BRANCO", preco_medio: 2.55, total_vendido: 2168 },
    { id_produto: "22423",  pontuacao: 0.9102, descricao: "PORTA-BOLO 3 ANDARES REGENCY", preco_medio: 12.75, total_vendido: 1891 },
    { id_produto: "47566",  pontuacao: 0.8834, descricao: "BANDEIROLAS FESTA", preco_medio: 4.95, total_vendido: 1744 },
    { id_produto: "85099B", pontuacao: 0.8612, descricao: "BOLSA GRANDE PONTO VERMELHO", preco_medio: 1.95, total_vendido: 1633 },
    { id_produto: "20725",  pontuacao: 0.8391, descricao: "LANCHEIRA PONTO VERMELHO RETRO", preco_medio: 1.65, total_vendido: 1590 },
    { id_produto: "22720",  pontuacao: 0.8203, descricao: "CONJUNTO 3 LATAS DESIGN DESPENSA", preco_medio: 4.95, total_vendido: 1422 },
    { id_produto: "21212",  pontuacao: 0.7989, descricao: "PACK 72 FORMINHAS PONTO RETRÔ", preco_medio: 1.25, total_vendido: 1381 },
    { id_produto: "22197",  pontuacao: 0.7734, descricao: "EMBALAGEM PIPOCA PEQUENA", preco_medio: 0.85, total_vendido: 1244 },
  ],
  clientes_similares: MOCK_SIMILARES(id).clientes_similares.slice(0, 8),
});

const MOCK_CLIENTES = Array.from({ length: 20 }, (_, i) => String(12300 + i * 37));

// ─── Auxiliares de API ────────────────────────────────────────────────────────
async function buscarAPI(caminho, mock) {
  try {
    const r = await fetch(`${API}${caminho}`);
    if (!r.ok) throw new Error(`${r.status}`);
    return { dados: await r.json(), ao_vivo: true };
  } catch {
    return { dados: typeof mock === "function" ? mock() : mock, ao_vivo: false };
  }
}

// ─── Helpers visuais ──────────────────────────────────────────────────────────
const sim2cor = (s) => {
  if (s >= 0.9) return "#22d3ee";
  if (s >= 0.75) return "#818cf8";
  if (s >= 0.6) return "#fb923c";
  return "#6b7280";
};

// ══════════════════════════════════════════════════════════════════════════════
// SUBCOMPONENTES
// ══════════════════════════════════════════════════════════════════════════════

function CartaoEstatistica({ icone: Icone, rotulo, valor, sub, destaque }) {
  return (
    <div style={{
      background: "rgba(15,23,42,0.7)",
      border: `1px solid ${destaque}22`,
      borderRadius: 12,
      padding: "18px 20px",
      display: "flex",
      alignItems: "flex-start",
      gap: 14,
      backdropFilter: "blur(12px)",
      position: "relative",
      overflow: "hidden",
    }}>
      <div style={{
        position: "absolute", top: 0, right: 0,
        width: 80, height: 80,
        background: `radial-gradient(circle at 80% 20%, ${destaque}15, transparent 70%)`,
      }} />
      <div style={{
        width: 40, height: 40, borderRadius: 10,
        background: `${destaque}18`, display: "flex",
        alignItems: "center", justifyContent: "center", flexShrink: 0,
      }}>
        <Icone size={20} color={destaque} />
      </div>
      <div>
        <div style={{ color: "#94a3b8", fontSize: 11, fontFamily: "'JetBrains Mono', monospace", letterSpacing: 1, textTransform: "uppercase" }}>{rotulo}</div>
        <div style={{ color: "#f1f5f9", fontSize: 26, fontWeight: 700, lineHeight: 1.1, fontFamily: "'Space Grotesk', sans-serif", marginTop: 2 }}>{valor}</div>
        {sub && <div style={{ color: "#475569", fontSize: 11, marginTop: 3 }}>{sub}</div>}
      </div>
    </div>
  );
}

function LinhaClienteSimilar({ item, posicao }) {
  const pct = Math.round(item.similaridade * 100);
  return (
    <div style={{
      display: "grid",
      gridTemplateColumns: "28px 1fr 100px 80px 80px 70px",
      alignItems: "center",
      gap: 12,
      padding: "10px 14px",
      borderRadius: 8,
      background: posicao % 2 === 0 ? "rgba(30,41,59,0.4)" : "transparent",
      fontSize: 13,
    }}>
      <span style={{ color: "#475569", fontFamily: "monospace", fontSize: 11 }}>#{posicao}</span>
      <span style={{ color: "#e2e8f0", fontFamily: "monospace" }}>{item.id_cliente}</span>
      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
        <div style={{
          height: 5, borderRadius: 3, width: `${pct}%`, maxWidth: 70,
          background: `linear-gradient(90deg, ${sim2cor(item.similaridade)}, ${sim2cor(item.similaridade)}99)`,
        }} />
        <span style={{ color: sim2cor(item.similaridade), fontFamily: "monospace", fontSize: 11 }}>{item.similaridade.toFixed(3)}</span>
      </div>
      <span style={{ color: "#94a3b8", textAlign: "right" }}>{item.metadados?.total_produtos ?? "—"}</span>
      <span style={{ color: "#94a3b8", textAlign: "right" }}>£{(item.metadados?.receita_total ?? 0).toFixed(0)}</span>
      <span style={{ color: "#94a3b8", textAlign: "right" }}>{item.metadados?.total_compras ?? "—"}</span>
    </div>
  );
}

function CartaoProdutoRec({ rec, posicao }) {
  return (
    <div style={{
      background: "rgba(15,23,42,0.6)",
      border: "1px solid rgba(99,102,241,0.15)",
      borderRadius: 10,
      padding: "14px 16px",
      display: "flex",
      gap: 14,
      alignItems: "flex-start",
    }}>
      <div style={{
        width: 36, height: 36, borderRadius: 8,
        background: "rgba(99,102,241,0.15)",
        display: "flex", alignItems: "center", justifyContent: "center",
        flexShrink: 0, fontSize: 13, fontWeight: 700, color: "#818cf8",
        fontFamily: "monospace",
      }}>
        {posicao}
      </div>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontSize: 13, fontWeight: 600, color: "#e2e8f0", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", marginBottom: 4 }}>
          {rec.descricao || rec.id_produto}
        </div>
        <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
          <span style={{ color: "#64748b", fontSize: 11, fontFamily: "monospace" }}>ID: {rec.id_produto}</span>
          <span style={{ color: "#22c55e", fontSize: 11, fontFamily: "monospace" }}>£{rec.preco_medio.toFixed(2)}</span>
          <span style={{ color: "#94a3b8", fontSize: 11 }}>{rec.total_vendido.toLocaleString()} vendidos</span>
        </div>
        <div style={{ marginTop: 8, display: "flex", alignItems: "center", gap: 8 }}>
          <div style={{ height: 4, borderRadius: 2, flex: 1, background: "rgba(99,102,241,0.15)", position: "relative", overflow: "hidden" }}>
            <div style={{
              position: "absolute", left: 0, top: 0, bottom: 0,
              width: `${Math.round(rec.pontuacao * 100)}%`,
              background: "linear-gradient(90deg, #6366f1, #22d3ee)",
              borderRadius: 2,
            }} />
          </div>
          <span style={{ color: "#818cf8", fontSize: 11, fontFamily: "monospace", flexShrink: 0 }}>
            {(rec.pontuacao * 100).toFixed(1)}%
          </span>
        </div>
      </div>
    </div>
  );
}

function VizEmbedding({ vetor }) {
  if (!vetor || vetor.length === 0) return null;
  const tam = 160;
  const n = 36;
  const pts = Array.from({ length: n }, (_, i) => {
    const theta = (i / n) * Math.PI * 2;
    const r = 52 + vetor[i % vetor.length] * 26;
    return { x: tam / 2 + Math.cos(theta) * r, y: tam / 2 + Math.sin(theta) * r, v: vetor[i % vetor.length] };
  });
  return (
    <svg width={tam} height={tam} style={{ overflow: "visible" }}>
      {pts.map((p, i) => (
        <circle key={i} cx={p.x} cy={p.y} r={2.5}
          fill={p.v > 0 ? "#22d3ee" : "#f43f5e"}
          opacity={0.6 + Math.abs(p.v) * 0.4}
        />
      ))}
      <circle cx={tam / 2} cy={tam / 2} r={3} fill="#fff" opacity={0.9} />
    </svg>
  );
}

// ══════════════════════════════════════════════════════════════════════════════
// APLICAÇÃO PRINCIPAL
// ══════════════════════════════════════════════════════════════════════════════

export default function VecRecomDashboard() {
  const [aba, setAba]                         = useState("visao_geral");
  const [infoModelo, setInfoModelo]           = useState(null);
  const [apiAoVivo, setApiAoVivo]             = useState(false);
  const [idCliente, setIdCliente]             = useState("12346");
  const [topK, setTopK]                       = useState(100);
  const [topN, setTopN]                       = useState(8);
  const [carregando, setCarregando]           = useState(false);
  const [resultadoRec, setResultadoRec]       = useState(null);
  const [resultadoSim, setResultadoSim]       = useState(null);
  const [clientes, setClientes]               = useState([]);
  const [vetorEmb, setVetorEmb]               = useState(null);
  const [statusTreino, setStatusTreino]       = useState(null);

  useEffect(() => {
    buscarAPI("/modelo/info", MOCK_INFO_MODELO).then(({ dados, ao_vivo }) => {
      setInfoModelo(dados);
      setApiAoVivo(ao_vivo);
    });
    buscarAPI("/clientes?pagina=1&tamanho=20", { clientes: MOCK_CLIENTES }).then(({ dados }) => {
      setClientes(dados.clientes || []);
    });
  }, []);

  const executarRecomendacao = useCallback(async () => {
    if (!idCliente.trim()) return;
    setCarregando(true);
    setResultadoRec(null);
    setResultadoSim(null);
    setVetorEmb(null);

    const [resRec, resSim, resEmb] = await Promise.all([
      buscarAPI(
        `/clientes/${idCliente}/recomendar?top_k_clientes=${topK}&top_n_produtos=${topN}`,
        () => MOCK_RECS(idCliente)
      ),
      buscarAPI(
        `/clientes/${idCliente}/similares?top_k=${topK}`,
        () => MOCK_SIMILARES(idCliente)
      ),
      buscarAPI(
        `/clientes/${idCliente}/embedding`,
        { vetor: Array.from({ length: 64 }, () => (Math.random() - 0.5) * 2) }
      ),
    ]);

    setResultadoRec(resRec.dados);
    setResultadoSim(resSim.dados);
    setVetorEmb(resEmb.dados?.vetor || null);
    setCarregando(false);
  }, [idCliente, topK, topN]);

  const dispararTreinamento = async () => {
    const r = await buscarAPI("/treinar", { status: "treinamento_iniciado" });
    setStatusTreino(r.dados?.status || "iniciado");
    setTimeout(() => setStatusTreino(null), 5000);
  };

  const abas = [
    { id: "visao_geral",   rotulo: "Visão Geral",       icone: Activity },
    { id: "recomendar",    rotulo: "Recomendações",      icone: Star },
    { id: "similares",     rotulo: "Clientes Similares", icone: Users },
    { id: "arquitetura",   rotulo: "Arquitetura",        icone: Cpu },
  ];

  return (
    <div style={{
      minHeight: "100vh",
      background: "#020817",
      color: "#e2e8f0",
      fontFamily: "'Inter', system-ui, sans-serif",
      position: "relative",
      overflow: "hidden",
    }}>
      {/* Brilho de fundo */}
      <div style={{
        position: "fixed", inset: 0, pointerEvents: "none",
        background: "radial-gradient(ellipse 80% 50% at 50% -10%, rgba(99,102,241,0.12), transparent)",
      }} />
      <div style={{
        position: "fixed", bottom: -100, right: -100, width: 500, height: 500,
        background: "radial-gradient(circle, rgba(34,211,238,0.05), transparent 70%)",
        pointerEvents: "none",
      }} />

      {/* ── Cabeçalho ── */}
      <header style={{
        borderBottom: "1px solid rgba(99,102,241,0.2)",
        padding: "0 32px",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        height: 60,
        backdropFilter: "blur(20px)",
        position: "sticky", top: 0, zIndex: 100,
        background: "rgba(2,8,23,0.85)",
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <div style={{
            width: 32, height: 32, borderRadius: 8,
            background: "linear-gradient(135deg, #6366f1, #22d3ee)",
            display: "flex", alignItems: "center", justifyContent: "center",
          }}>
            <Zap size={16} color="#fff" />
          </div>
          <span style={{ fontWeight: 700, fontSize: 16, letterSpacing: -0.5 }}>VecRecom</span>
          <span style={{
            fontSize: 10, fontFamily: "monospace",
            background: "rgba(99,102,241,0.15)",
            border: "1px solid rgba(99,102,241,0.3)",
            color: "#818cf8", padding: "2px 7px", borderRadius: 4,
          }}>v1.0 produção</span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 20 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
            <div style={{
              width: 6, height: 6, borderRadius: "50%",
              background: apiAoVivo ? "#22c55e" : "#f59e0b",
              boxShadow: `0 0 6px ${apiAoVivo ? "#22c55e" : "#f59e0b"}`,
            }} />
            <span style={{ color: "#64748b" }}>{apiAoVivo ? "API conectada" : "Modo demonstração"}</span>
          </div>
          <button onClick={dispararTreinamento} style={{
            display: "flex", alignItems: "center", gap: 6,
            background: "rgba(99,102,241,0.15)",
            border: "1px solid rgba(99,102,241,0.3)",
            color: "#818cf8", padding: "6px 14px", borderRadius: 7,
            cursor: "pointer", fontSize: 12, fontWeight: 500,
          }}>
            <RefreshCw size={12} />
            Retreinar
          </button>
        </div>
      </header>

      {statusTreino && (
        <div style={{
          background: "rgba(34,197,94,0.1)", borderBottom: "1px solid rgba(34,197,94,0.3)",
          padding: "8px 32px", fontSize: 12, color: "#22c55e",
          display: "flex", alignItems: "center", gap: 8,
        }}>
          <CheckCircle2 size={14} /> Treinamento enfileirado. Acompanhe em GET /saude.
        </div>
      )}

      <div style={{ display: "flex" }}>
        {/* ── Navegação lateral ── */}
        <nav style={{
          width: 210, minHeight: "calc(100vh - 60px)",
          borderRight: "1px solid rgba(99,102,241,0.15)",
          padding: "20px 12px",
          position: "sticky", top: 60, height: "fit-content",
          flexShrink: 0,
        }}>
          {abas.map(({ id, rotulo, icone: Icone }) => (
            <button key={id} onClick={() => setAba(id)} style={{
              display: "flex", alignItems: "center", gap: 10,
              width: "100%", padding: "9px 12px",
              borderRadius: 8, border: "none", cursor: "pointer",
              marginBottom: 2,
              background: aba === id ? "rgba(99,102,241,0.15)" : "transparent",
              color: aba === id ? "#818cf8" : "#64748b",
              fontSize: 13, fontWeight: aba === id ? 600 : 400,
              borderLeft: aba === id ? "2px solid #6366f1" : "2px solid transparent",
              textAlign: "left",
            }}>
              <Icone size={15} />
              {rotulo}
            </button>
          ))}

          <div style={{ marginTop: 24, padding: "0 12px" }}>
            <div style={{ color: "#334155", fontSize: 10, fontFamily: "monospace", marginBottom: 8, textTransform: "uppercase", letterSpacing: 1 }}>
              Clientes de Exemplo
            </div>
            {clientes.slice(0, 8).map(id => (
              <button key={id} onClick={() => { setIdCliente(id); setAba("recomendar"); }} style={{
                display: "block", width: "100%", textAlign: "left",
                padding: "5px 8px", borderRadius: 5, border: "none",
                cursor: "pointer", background: "transparent",
                color: idCliente === id ? "#22d3ee" : "#475569",
                fontSize: 11, fontFamily: "monospace",
                marginBottom: 1,
              }}>
                {id}
              </button>
            ))}
          </div>
        </nav>

        {/* ── Conteúdo principal ── */}
        <main style={{ flex: 1, padding: "28px 32px", maxWidth: 960 }}>

          {/* ABA: VISÃO GERAL */}
          {aba === "visao_geral" && infoModelo && (
            <div>
              <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 4, letterSpacing: -0.5 }}>
                Visão Geral do Sistema
              </h1>
              <p style={{ color: "#64748b", fontSize: 13, marginBottom: 24 }}>
                Modelo Two-Tower TensorFlow · Banco vetorial ChromaDB · Dataset Online Retail II
              </p>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 14, marginBottom: 28 }}>
                <CartaoEstatistica icone={Users}    rotulo="Clientes"       valor={infoModelo.n_clientes.toLocaleString()} sub="no vocabulário de treino" destaque="#22d3ee" />
                <CartaoEstatistica icone={Package}  rotulo="Produtos"       valor={infoModelo.n_produtos.toLocaleString()} sub="SKUs únicos"              destaque="#818cf8" />
                <CartaoEstatistica icone={Database} rotulo="Dim. Embedding" valor={infoModelo.dim_embedding}               sub="normalizado L2"           destaque="#fb923c" />
                <CartaoEstatistica icone={Activity} rotulo="Vetores Clientes" valor={infoModelo.chroma_clientes.toLocaleString()} sub="persistidos no ChromaDB" destaque="#22c55e" />
                <CartaoEstatistica icone={Activity} rotulo="Vetores Produtos" valor={infoModelo.chroma_produtos.toLocaleString()} sub="persistidos no ChromaDB" destaque="#f43f5e" />
                <CartaoEstatistica icone={Clock}    rotulo="Último Treino"  valor={infoModelo.treinado_em.slice(0, 10)}    sub={infoModelo.treinado_em.slice(11, 19)} destaque="#a78bfa" />
              </div>

              <div style={{
                background: "rgba(15,23,42,0.5)",
                border: "1px solid rgba(99,102,241,0.15)",
                borderRadius: 12, padding: "20px 24px",
              }}>
                <h2 style={{ fontSize: 14, fontWeight: 600, marginBottom: 16, color: "#94a3b8" }}>
                  Fluxo de Predição
                </h2>
                {[
                  ["1", "ID do Cliente",       "Identificador de entrada do cliente",                            "#22d3ee"],
                  ["2", "model.predict()",      "torre_cliente.predict([idx_cliente]) → float32[64]",            "#818cf8"],
                  ["3", "ChromaDB ANN",         "Busca os 100 vetores de clientes mais próximos (cosseno)",      "#fb923c"],
                  ["4", "Pontuação Colaborativa","Σ similaridade × log(receita) por produto",                    "#22c55e"],
                  ["5", "Ranqueamento e Filtro", "Remove produtos já comprados, ordena por pontuação",           "#f43f5e"],
                  ["6", "Top-N Produtos",        "Retorna recomendações ranqueadas com metadados",               "#a78bfa"],
                ].map(([num, titulo, desc, cor]) => (
                  <div key={num} style={{ display: "flex", gap: 14, marginBottom: 12, alignItems: "flex-start" }}>
                    <div style={{
                      width: 26, height: 26, borderRadius: 6,
                      background: `${cor}18`, color: cor,
                      display: "flex", alignItems: "center", justifyContent: "center",
                      fontSize: 11, fontWeight: 700, flexShrink: 0,
                    }}>{num}</div>
                    <div>
                      <div style={{ fontSize: 13, fontWeight: 600, color: "#e2e8f0" }}>{titulo}</div>
                      <div style={{ fontSize: 11, color: "#64748b", marginTop: 1 }}>{desc}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* ABA: RECOMENDAÇÕES */}
          {aba === "recomendar" && (
            <div>
              <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 4, letterSpacing: -0.5 }}>
                Recomendações de Produtos
              </h1>
              <p style={{ color: "#64748b", fontSize: 13, marginBottom: 20 }}>
                Filtragem colaborativa via 100-NN no espaço de embeddings de clientes
              </p>

              {/* Controles */}
              <div style={{
                display: "flex", gap: 12, flexWrap: "wrap", alignItems: "flex-end",
                background: "rgba(15,23,42,0.5)",
                border: "1px solid rgba(99,102,241,0.15)",
                borderRadius: 10, padding: "16px 20px", marginBottom: 24,
              }}>
                <div style={{ flex: 2, minWidth: 160 }}>
                  <label style={{ display: "block", fontSize: 11, color: "#64748b", marginBottom: 5, fontFamily: "monospace", textTransform: "uppercase" }}>
                    ID do Cliente
                  </label>
                  <input value={idCliente} onChange={e => setIdCliente(e.target.value)}
                    style={{
                      width: "100%", padding: "8px 12px", borderRadius: 7,
                      background: "rgba(30,41,59,0.8)",
                      border: "1px solid rgba(99,102,241,0.25)",
                      color: "#e2e8f0", fontSize: 13, fontFamily: "monospace",
                      outline: "none", boxSizing: "border-box",
                    }}
                  />
                </div>
                <div>
                  <label style={{ display: "block", fontSize: 11, color: "#64748b", marginBottom: 5, fontFamily: "monospace", textTransform: "uppercase" }}>
                    Vizinhos Top-K
                  </label>
                  <select value={topK} onChange={e => setTopK(+e.target.value)} style={{
                    padding: "8px 12px", borderRadius: 7,
                    background: "rgba(30,41,59,0.8)",
                    border: "1px solid rgba(99,102,241,0.25)",
                    color: "#e2e8f0", fontSize: 13,
                  }}>
                    {[20, 50, 100, 200].map(v => <option key={v}>{v}</option>)}
                  </select>
                </div>
                <div>
                  <label style={{ display: "block", fontSize: 11, color: "#64748b", marginBottom: 5, fontFamily: "monospace", textTransform: "uppercase" }}>
                    Produtos Top-N
                  </label>
                  <select value={topN} onChange={e => setTopN(+e.target.value)} style={{
                    padding: "8px 12px", borderRadius: 7,
                    background: "rgba(30,41,59,0.8)",
                    border: "1px solid rgba(99,102,241,0.25)",
                    color: "#e2e8f0", fontSize: 13,
                  }}>
                    {[5, 8, 10, 15, 20].map(v => <option key={v}>{v}</option>)}
                  </select>
                </div>
                <button onClick={executarRecomendacao} disabled={carregando} style={{
                  display: "flex", alignItems: "center", gap: 8,
                  padding: "9px 22px", borderRadius: 8,
                  background: carregando ? "rgba(99,102,241,0.3)" : "linear-gradient(135deg, #6366f1, #4f46e5)",
                  border: "none", color: "#fff", cursor: carregando ? "not-allowed" : "pointer",
                  fontSize: 13, fontWeight: 600,
                }}>
                  {carregando
                    ? <><RefreshCw size={14} style={{ animation: "girar 1s linear infinite" }} /> Processando…</>
                    : <><Zap size={14} /> Predizer</>}
                </button>
              </div>

              {resultadoRec && (
                <div>
                  <div style={{ display: "flex", gap: 10, marginBottom: 18, flexWrap: "wrap", alignItems: "center" }}>
                    <span style={{
                      fontSize: 11, fontFamily: "monospace",
                      background: "rgba(34,211,238,0.1)", color: "#22d3ee",
                      border: "1px solid rgba(34,211,238,0.25)",
                      padding: "3px 10px", borderRadius: 4,
                    }}>
                      {resultadoRec.metodo}
                    </span>
                    <span style={{ color: "#475569", fontSize: 12 }}>
                      Cliente {resultadoRec.id_cliente} · {resultadoRec.top_k_clientes} vizinhos · {resultadoRec.recomendacoes.length} produtos
                    </span>
                    {vetorEmb && (
                      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <VizEmbedding vetor={vetorEmb} />
                        <span style={{ color: "#475569", fontSize: 11, fontFamily: "monospace" }}>
                          embedding [{vetorEmb.length}d]
                        </span>
                      </div>
                    )}
                  </div>

                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(280px, 1fr))", gap: 12 }}>
                    {resultadoRec.recomendacoes.map((r, i) => (
                      <CartaoProdutoRec key={r.id_produto} rec={r} posicao={i + 1} />
                    ))}
                  </div>
                </div>
              )}

              {!resultadoRec && !carregando && (
                <div style={{ textAlign: "center", padding: "60px 0", color: "#334155" }}>
                  <Zap size={40} style={{ margin: "0 auto 12px", opacity: 0.4 }} />
                  <p style={{ fontSize: 14 }}>Informe um ID de cliente e clique em Predizer</p>
                </div>
              )}
            </div>
          )}

          {/* ABA: CLIENTES SIMILARES */}
          {aba === "similares" && (
            <div>
              <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 4, letterSpacing: -0.5 }}>
                Clientes Similares
              </h1>
              <p style={{ color: "#64748b", fontSize: 13, marginBottom: 20 }}>
                Recuperação ANN via ChromaDB · similaridade cosseno no espaço de 64 dimensões
              </p>

              <div style={{ display: "flex", gap: 12, marginBottom: 24 }}>
                <input value={idCliente} onChange={e => setIdCliente(e.target.value)}
                  placeholder="ID do cliente…"
                  style={{
                    flex: 1, padding: "8px 12px", borderRadius: 7,
                    background: "rgba(30,41,59,0.8)",
                    border: "1px solid rgba(99,102,241,0.25)",
                    color: "#e2e8f0", fontSize: 13, fontFamily: "monospace",
                    outline: "none",
                  }}
                />
                <button onClick={executarRecomendacao} disabled={carregando} style={{
                  padding: "8px 20px", borderRadius: 7,
                  background: "linear-gradient(135deg, #6366f1, #4f46e5)",
                  border: "none", color: "#fff", cursor: "pointer",
                  fontSize: 13, fontWeight: 600,
                }}>
                  {carregando ? "…" : "Buscar"}
                </button>
              </div>

              {resultadoSim && (
                <div style={{
                  background: "rgba(15,23,42,0.5)",
                  border: "1px solid rgba(99,102,241,0.15)",
                  borderRadius: 12, overflow: "hidden",
                }}>
                  <div style={{
                    display: "grid",
                    gridTemplateColumns: "28px 1fr 100px 80px 80px 70px",
                    gap: 12, padding: "10px 14px",
                    borderBottom: "1px solid rgba(99,102,241,0.15)",
                    fontSize: 10, fontFamily: "monospace", color: "#475569",
                    textTransform: "uppercase", letterSpacing: 1,
                  }}>
                    <span>#</span><span>Cliente</span><span>Similaridade</span>
                    <span style={{ textAlign: "right" }}>Produtos</span>
                    <span style={{ textAlign: "right" }}>Receita</span>
                    <span style={{ textAlign: "right" }}>Pedidos</span>
                  </div>
                  {resultadoSim.clientes_similares.map((cs, i) => (
                    <LinhaClienteSimilar key={cs.id_cliente} item={cs} posicao={i + 1} />
                  ))}
                </div>
              )}
            </div>
          )}

          {/* ABA: ARQUITETURA */}
          {aba === "arquitetura" && (
            <div>
              <h1 style={{ fontSize: 22, fontWeight: 700, marginBottom: 4 }}>Arquitetura</h1>
              <p style={{ color: "#64748b", fontSize: 13, marginBottom: 24 }}>
                Design completo do sistema — modelo Two-Tower + ChromaDB + FastAPI
              </p>

              {[
                {
                  titulo: "Pipeline de Treinamento (pipeline_treinamento.py)",
                  cor: "#22d3ee",
                  itens: [
                    "Dataset: Online Retail II (Kaggle/UCI) — +500k transações de e-commerce britânico",
                    "Pré-processamento: filtro IQR, feedback implícito = log(quantidade × preço), LabelEncoder",
                    "Torre do Cliente: Embedding(n_clientes, 64) → BN → Dense(128) → Dense(64) → NormL2",
                    "Torre do Produto:  Embedding(n_produtos, 64) → BN → Dense(128) → Dense(64) → NormL2",
                    "Loss: softmax contrastiva in-batch com temperatura=0.07",
                    "Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint",
                  ],
                },
                {
                  titulo: "Banco de Dados Vetorial (ChromaDB)",
                  cor: "#818cf8",
                  itens: [
                    "PersistentClient com índice HNSW local",
                    "Coleção `clientes`: 4.338 vetores + metadados (receita, produtos, compras)",
                    "Coleção `produtos`: 3.642 vetores + metadados (descrição, preço, vendidos)",
                    "Métrica de distância: similaridade cosseno",
                    "Consulta: top-K ANN em O(log n) via HNSW",
                    "Alternativa: extensão pgvector do PostgreSQL (schema SQL incluído)",
                  ],
                },
                {
                  titulo: "Predição (servico_predicao.py)",
                  cor: "#fb923c",
                  itens: [
                    "torre_cliente.predict([idx_cliente]) → vetor float32[64]",
                    "col_clientes.query(embedding, n_results=100) → vizinhos mais próximos",
                    "Agrega produtos dos vizinhos: Σ similaridade × log(receita)",
                    "Filtra produtos já comprados pelo cliente alvo",
                    "Enriquece com metadados de produtos da coleção `produtos` do ChromaDB",
                    "Fallback: ANN direta entre torres se interações não estiverem carregadas",
                  ],
                },
                {
                  titulo: "FastAPI (main.py)",
                  cor: "#22c55e",
                  itens: [
                    "GET /clientes/{id}/recomendar  — pipeline completo de recomendação",
                    "GET /clientes/{id}/similares   — 100 clientes mais próximos",
                    "GET /clientes/{id}/embedding   — vetor de embedding bruto",
                    "GET /produtos/{id}/similares   — produtos similares via ANN",
                    "POST /treinar                  — job de treinamento em background",
                    "Inicialização: interações pré-carregadas para pontuação colaborativa",
                  ],
                },
              ].map(({ titulo, cor, itens }) => (
                <div key={titulo} style={{
                  background: "rgba(15,23,42,0.5)",
                  border: `1px solid ${cor}22`,
                  borderRadius: 10, padding: "16px 20px",
                  marginBottom: 14,
                }}>
                  <h3 style={{ fontSize: 13, fontWeight: 600, color: cor, marginBottom: 12, fontFamily: "monospace" }}>
                    {titulo}
                  </h3>
                  {itens.map(item => (
                    <div key={item} style={{ display: "flex", gap: 10, marginBottom: 6 }}>
                      <ChevronRight size={13} color={cor} style={{ flexShrink: 0, marginTop: 2 }} />
                      <span style={{ fontSize: 12, color: "#94a3b8", lineHeight: 1.5 }}>{item}</span>
                    </div>
                  ))}
                </div>
              ))}
            </div>
          )}
        </main>
      </div>

      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Space+Grotesk:wght@700&display=swap');
        @keyframes girar { to { transform: rotate(360deg); } }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        select option { background: #1e293b; }
      `}</style>
    </div>
  );
}
