# Texto para LinkedIn — VecRecom

---

## Versão Técnica (para recrutadores tech / devs)

Acabei de finalizar o **VecRecom**: um sistema de recomendação vetorial end-to-end, 
construído do zero e pronto para produção.

🧠 **O problema:** como recomendar produtos relevantes para um cliente sem depender 
de regras manuais ou modelos estáticos?

🏗️ **A solução:** uma arquitetura Two-Tower com TensorFlow, onde cliente e produto 
aprendem representações vetoriais independentes em um espaço de 64 dimensões — 
e o ChromaDB resolve a busca por vizinhos em tempo real.

**Stack técnico:**
→ TensorFlow (Two-Tower Neural Network com loss contrastiva in-batch)
→ ChromaDB com índice HNSW para busca ANN por similaridade cosseno
→ FastAPI com 9 endpoints REST e ciclo de vida gerenciado
→ Dataset real: Online Retail II (UCI/Kaggle) — +500k transações de e-commerce

**Fluxo de predição (a parte que mais me orgulho):**
1. `torre_cliente.predict([idx])` → vetor float32[64] normalizado L2
2. ChromaDB busca os **100 clientes mais similares** por distância cosseno
3. Agrega os produtos comprados por esses vizinhos: `Σ similaridade × log(receita)`
4. Filtra o que o cliente já comprou e entrega o top-N ranqueado

**Também inclui:**
✅ Dashboard React interativo  
✅ Suíte de testes com pytest (unitários + integração)  
✅ Docker Compose para deploy imediato  
✅ Schema alternativo com **pgvector** (extensão do PostgreSQL)  

O projeto completo está disponível no meu GitHub.  
Feedbacks são muito bem-vindos! 🚀

#MachineLearning #Python #TensorFlow #VectorDatabase #RecommendationSystem #FastAPI #MLOps

---

## Versão Didática (para audiência ampla)

Você já notou como a Netflix sabe exatamente o que você quer assistir?  
Ou como a Amazon "adivinhou" que você precisava daquele produto?

Por trás disso existe um conceito chamado **banco de dados vetorial** — e decidi 
construir um sistema assim do zero para entender como funciona na prática.

🔍 **A ideia central é elegante:**  
Em vez de comparar clientes por idade ou localização, treinamos uma rede neural 
que aprende a "comprimir" o comportamento de compra de cada cliente em um vetor 
de números. Clientes com hábitos parecidos ficam próximos nesse espaço matemático.

**Na hora de recomendar:**
1. O modelo transforma o cliente em um vetor (isso é o `model.predict()`)
2. Buscamos os 100 clientes mais parecidos no banco vetorial (ChromaDB)
3. Olhamos o que esses vizinhos compraram — e sugerimos o que o cliente ainda não viu

É como perguntar: *"quem é parecido comigo? o que eles compraram que eu ainda não vi?"*

📊 **O que usei:**
- Dataset real com meio milhão de transações de e-commerce britânico (Kaggle)
- TensorFlow para treinar o modelo de representação
- ChromaDB como banco vetorial (alternativa: PostgreSQL com extensão pgvector)
- FastAPI como API + React no dashboard

O interessante é que esse mesmo padrão é usado por Spotify, YouTube, Pinterest e 
praticamente todo grande sistema de recomendação do mundo.

Se quiser ver o código ou entender melhor alguma parte, deixa nos comentários! 💬

#DataScience #InteligenciaArtificial #MachineLearning #Python #Portfólio #Tecnologia

---

## Versão Curta (para engajamento rápido)

Construí um sistema de recomendação vetorial do zero — da rede neural ao deploy. 🎯

O núcleo do projeto: treinar uma **Two-Tower Neural Network** no TensorFlow, 
salvar os embeddings de 4.338 clientes e 3.642 produtos direto no ChromaDB 
e, na hora da predição, usar `model.predict()` + busca ANN para encontrar 
os 100 clientes mais similares e recomendar produtos por filtragem colaborativa.

Stack: TensorFlow · ChromaDB · FastAPI · React · pgvector (alternativa SQL)  
Dataset: Online Retail II — +500k transações reais (Kaggle/UCI)

Código no GitHub 👇  
O que vocês acham dessa abordagem? Usam pgvector ou preferem ChromaDB?

#MachineLearning #Python #DataScience #VectorSearch #Portfólio
