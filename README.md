# Manutenção Prescritiva com IA

Projeto do Processo Seletivo 02198/2026 — Desenvolvedor Full Stack Pleno (IA e Python) — SENAI/SC.

Pipeline completo: recebe um evento de sensor de vibração, decide se é um problema real
(ou só um estado operacional), busca ocorrências históricas parecidas (similaridade, não
classificação fechada), cruza com a documentação técnica da empresa (RAG) e devolve uma
instrução de correção — **ou recusa explicitamente**, quando não existe documento para o
problema identificado, em vez de inventar uma resposta.

`banner.csv` é o substituto do "banco de dados corporativo" citado no texto de negócio do enunciado (o case entrega os dados já como arquivo, não como acesso a um banco real) -- e o pipeline agora também **escreve de volta**: cada evento analisado é persistido em SQLite (`src/event_log.py`), fechando a seta bidirecional do diagrama entre "Solução Desenvolvida" e "database".

## Sumário

- [Arquitetura](#arquitetura)
- [Decisões técnicas e por quê](#decisões-técnicas-e-por-quê)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como rodar](#como-rodar)
- [Onde cada requisito do enunciado é atendido](#onde-cada-requisito-do-enunciado-é-atendido)
- [Limitações conhecidas e próximos passos](#limitações-conhecidas-e-próximos-passos)

## Arquitetura

```
                 ┌─────────────────────┐
  evento novo    │                     │      banner.csv (histórico)
  (JSON sensor) →│  1. fault_taxonomy  │←─────────────────────────────┐
                 │  (normaliza rótulo, │                               │
                 │  filtra estado x    │                               │
                 │  falha real)        │                               │
                 └──────────┬──────────┘                               │
                             │ falha real                               │
                             ▼                                          │
                 ┌─────────────────────┐                                │
                 │ 2. SimilarityEngine │  k-NN sobre features de sensor │
                 │   (scikit-learn)    │  normalizadas ─────────────────┘
                 └──────────┬──────────┘
                             │ tipo_defeito (decidido pelos DADOS,
                             │ não pelo texto do rótulo do operador)
                             ▼
                 ┌─────────────────────┐        docs/fault_docs (Doc1..6)
                 │  3. RAGEngine       │←──────────────────────────────┐
                 │  GATE 1: família    │                                │
                 │  documentada?       │        ┌─────────────────────┐│
                 │  GATE 2: score de   │←───────│ DocumentStore       ││
                 │  retrieval mínimo?  │        │ (TF-IDF por família) ││
                 └──────────┬──────────┘        └─────────────────────┘│
                             │ ok / sem_documentacao / recuperacao_fraca
                             ▼
                 ┌─────────────────────┐
                 │ 4. LLMClient        │  Stub (ativo) → Ollama/API (troca 1 linha)
                 │  gera a instrução   │
                 └──────────┬──────────┘
                             ▼
                 Tipo de defeito · Quantidade de ocorrências ·
                 Frequência de ocorrências · Instruções de solução
                             │
                             ▼
                 ┌─────────────────────┐
                 │ app/dashboard.py    │  Streamlit: estatísticas + chat +
                 │                     │  cadastro de novo documento
                 └─────────────────────┘
```

Módulos (`src/`): `fault_taxonomy.py` → `data_processing.py` → `similarity_engine.py` →
`document_store.py` → `llm_client.py` → `rag_engine.py` → `event_log.py` → `pipeline.py` (orquestra tudo, incluindo a gravação no histórico).

### Arquitetura técnica de implantação industrial

- **On-premise, dentro ou próximo da rede OT.** Sensores/PLCs ficam na rede OT; o servidor
  que roda `SimilarityEngine` + `DocumentStore` + LLM local fica numa zona segregada
  (referência: modelo de segmentação Purdue), trocando dados com o banco corporativo (IT)
  só pelos canais liberados por firewall industrial. Isso evita que dado de sensor da planta
  saia para fora, e funciona mesmo se a fábrica tiver internet instável/restrita.
- **Hardware alvo definido no enunciado:** estação comercial, até 32GB RAM + GPU 16GB VRAM
  dedicados, para a **inferência final** (o treino pode usar HPC à parte).
- **LLM local escolhido: o menor modelo prático, não o maior que cabe.** `OllamaLLMClient`
  usa por padrão `qwen2.5:0.5b` (500M parâmetros, ~400MB quantizado) -- roda em CPU, sem
  precisar da GPU de 16GB pra nada. Decisão consciente: quem carrega a qualidade da resposta
  é o RAG (o trecho certo do documento já vem recuperado antes do LLM entrar); o modelo só
  precisa reformular um texto que já está correto, não "saber" nada sozinho -- um modelo
  grande ali é custo sem ganho proporcional pra esse papel específico. O teto de 16GB VRAM
  do enunciado continua disponível caso se decida priorizar qualidade de texto sobre custo
  (trocar só o parâmetro `model=` por algo maior, ex. `qwen2.5:14b`), mas isso não é a
  configuração padrão daqui.
- **Ativação:** `LLM_BACKEND=ollama OLLAMA_MODEL=qwen2.5:0.5b streamlit run app/dashboard.py`
  (ou a mesma variável antes de `python -m tests.test_scenarios`). Sem essa variável de
  ambiente, roda `StubLLMClient` -- determinístico, sem custo, sem depender de rede.
- **O que foi testado e o que não foi.** A troca `stub -> Ollama` é só variável de ambiente
  (`src/llm_client.py:get_default_client`), e o parsing da resposta do `OllamaLLMClient` foi
  testado com um mock fiel ao formato documentado da API do Ollama (`/api/chat`, campo
  `message.content`). O que **não** foi possível testar aqui: uma chamada real a um Ollama
  rodando de verdade -- o ambiente onde este projeto foi montado bloqueia
  `ollama.com`/`registry.ollama.ai` na rede (só libera PyPI/npm/GitHub). Antes da entrega,
  rodar uma vez `ollama pull qwen2.5:0.5b` seguido de `ollama run qwen2.5:0.5b "teste"` pra
  confirmar que baixa e responde na sua máquina.

## Decisões técnicas e por quê

Cada decisão abaixo foi tomada assim de propósito — são as perguntas mais prováveis da
entrevista, então ficam documentadas aqui com o raciocínio, não só o "o quê".

**k-NN em vez de classificador fechado.** O enunciado é explícito: a solução "não depende
necessariamente da classificação prévia de falhas conhecidas". k-NN devolve evidência (os
vizinhos, com distância e data), não só um rótulo — e degrada com honestidade (confiança
baixa) quando o evento novo não parece com nada do histórico, em vez de forçar uma classe.

**O JSON de entrada tem um campo `fault`, mas o sistema não confia cegamente nele.**
O exemplo do enunciado já vem com `"fault":"cocked_rotor_2"` preenchido — interpretamos como
a anotação do operador, uma pista, não uma verdade absoluta. `pipeline.py` roda o motor de
similaridade sobre os **dados de sensor** e é ele quem decide o `tipo_defeito` final. Isso
foi validado na prática: o evento id 36491 veio rotulado pelo operador como `cocked_rotor`,
mas o motor de similaridade (robusto a variações de k de 3 a 31) aponta `desalinhado` com
confiança 0.4 — as duas assinaturas de vibração realmente se sobrepõem nessa região do
dataset (ver `notebooks/01_eda.ipynb`, Seção 4). Fica registrado como comportamento
esperado, não bug: o sistema corrige/questiona o operador quando o dado não bate.

**TF-IDF em vez de embeddings neurais pros documentos.** Corpus pequeno (6 documentos,
~180 chunks) com vocabulário técnico bem específico por categoria — TF-IDF + cosseno já
separa bem, sem custar um download de modelo de centenas de MB nem dependência de torch
(o ambiente de prototipagem tinha pouco disco). Documentado como troca consciente: para
uma base maior ou com mais sobreposição de vocabulário, o próximo passo é
sentence-transformers + Chroma/Qdrant, sem mudar a interface de `DocumentStore`.

**Retrieval restrito por família, não busca aberta entre documentos.** Testamos busca
aberta com a query "eccentric_rotor rotor excentrico" e ela pontuou 0.345 contra o Doc6
(cocked rotor) — as duas falhas compartilham a palavra "rotor" e quase geraram um falso
positivo (citar o documento errado). Como a família já vem decidida de forma determinística
pelo motor de similaridade, `retrieve_for_family()` restringe a busca textual aos chunks
daquela família — ela só precisa decidir qual trecho citar, não competir entre documentos.

**Anti-alucinação em duas camadas (`rag_engine.py`).** GATE 1 (duro): a família precisa
estar em `DOCUMENTED_FAULT_FAMILIES` — checagem determinística, não depende de nenhum score.
GATE 2 (retrieval, defesa em profundidade): mesmo com família documentada, se o melhor
trecho recuperado tiver score abaixo de 0.08 (calibrado testando os 9 tipos documentados
contra uma pergunta irrelevante — ver `notebooks` e commits de teste), a resposta não
inventa, sinaliza revisão manual. As 3 famílias reais confirmadas sem documento
(`eccentric_rotor`, `ventoinha`, `falta_fase`) não são um cenário de teste artificial — juntas
somam ~18% de todas as linhas de falha do dataset real.

**151 rótulos brutos → taxonomia normalizada (`fault_taxonomy.py`).** O dataset real tem
muito mais ruído do que os "5 estados + resto é falha" do enunciado: metadados de bancada
colados no nome (`_pos_2`, `_adxl_0/1`, `_carga`, `_novo`/`_antigo`) e erros de digitação
(`dedesbalanceado_adxl_1`, `cockecocked_adxl_0`). A normalização foi validada contra os
166.796 registros reais: 100% classificados, zero `NAO_MAPEADO`.

## Estrutura do repositório

```
├── app/
│   └── dashboard.py          # Streamlit -- camada de apresentação
├── data/                     # coloque banner.csv aqui (não versionado, ver .gitignore)
├── docs/
│   ├── fault_docs/            # Doc1..Doc6.pdf originais (fornecidos no case)
│   └── fault_docs_txt/        # texto extraído (usado pelo DocumentStore)
├── notebooks/
│   └── 01_eda.ipynb          # EDA já executada, com achados documentados
├── scripts/
│   └── build_notebook.py     # como o notebook foi gerado (reprodutibilidade)
├── src/
│   ├── fault_taxonomy.py     # normalização dos 151 rótulos brutos
│   ├── data_processing.py    # carga do CSV + features
│   ├── similarity_engine.py  # k-NN sobre histórico de falhas
│   ├── document_store.py     # TF-IDF sobre os documentos orientativos
│   ├── llm_client.py         # Stub (ativo) + esqueletos Ollama/API
│   ├── rag_engine.py         # recuperação + geração + regra de recusa
│   ├── event_log.py          # persistência (SQLite) dos eventos analisados
│   └── pipeline.py           # orquestra tudo (usado pelo dashboard e pelos testes)
├── tests/
│   └── test_scenarios.py     # os 3 cenários obrigatórios + 1 caso extra
├── requirements.txt
└── README.md
```

## Como rodar (Windows)

Passo a passo completo, do zero, para instalar e executar o projeto em outra máquina.

### 1. Pré-requisitos

- Python 3.10 ou superior instalado ([python.org/downloads](https://www.python.org/downloads/)).
- Confirmar instalação:
  ```powershell
  python --version
  ```

### 2. Obter o código

```powershell
git clone <url-do-repositorio>
cd manutencao-prescritiva-ia
```

### 3. Instalar dependências

```powershell
pip install -r requirements.txt
```

Confirmar que o Streamlit foi instalado:
```powershell
pip show streamlit
```

> No Windows, o comando `streamlit` isolado pode não ser reconhecido caso a pasta de scripts do Python não esteja no PATH. Por isso, todos os comandos abaixo usam a forma `python -m streamlit`, que funciona independente do PATH.

### 4. Preparar os dados

Copiar o arquivo `banner.csv` para dentro da pasta `data/` (não é versionado no Git):
```
data\banner.csv
```

### 5. Validar a instalação

```powershell
python tests/test_scenarios.py
```
Deve finalizar exibindo os 4 cenários de teste processados sem erro.

### 6. Executar o dashboard

```powershell
python -m streamlit run app/dashboard.py
```

Na primeira execução, o Streamlit pode pedir um e-mail de cadastro. Apertar Enter em branco pula a etapa. Para evitar esse prompt permanentemente:
```powershell
mkdir "$env:USERPROFILE\.streamlit" -Force
'[general]' | Set-Content "$env:USERPROFILE\.streamlit\credentials.toml"
'email = ""' | Add-Content "$env:USERPROFILE\.streamlit\credentials.toml"
```

O dashboard abre automaticamente em `http://localhost:8501`.

### 7. (Opcional) Ativar o LLM real via Ollama

Por padrão, a geração de instruções usa um cliente stub (baseado em regras), sem depender de infraestrutura externa. Para usar um modelo de linguagem real rodando localmente:

1. Instalar o Ollama: [ollama.com/download/windows](https://ollama.com/download/windows).
2. Abrir um terminal novo (necessário para carregar o PATH atualizado) e baixar o modelo:
   ```powershell
   ollama pull qwen2.5:0.5b
   ```
3. Confirmar que o serviço está no ar:
   ```powershell
   curl http://localhost:11434/api/tags
   ```
4. Ativar o backend antes de subir o dashboard, no mesmo terminal:
   ```powershell
   $env:LLM_BACKEND="ollama"
   python -m streamlit run app/dashboard.py
   ```

### 8. Problemas comuns

| Sintoma | Causa provável | Solução |
|---|---|---|
| `streamlit : O termo 'streamlit' não é reconhecido...` | Pasta de scripts do Python fora do PATH | Usar `python -m streamlit run app/dashboard.py` em vez de `streamlit run ...` |
| Terminal trava pedindo "Email:" | Primeira execução do Streamlit | Enter em branco, ou criar o `credentials.toml` (passo 6) |
| `ERROR: Invalid requirement: '$env:LLM_BACKEND=...'` ao instalar dependências | Comando de terminal colado por engano dentro do `requirements.txt` | Abrir o arquivo e remover a linha, deixando só nomes de pacotes |
| Resposta mostra `[gerado por StubLLMClient...]` mesmo com Ollama ativo | Variável de ambiente definida em terminal/sessão diferente do `streamlit run` | Rodar `$env:LLM_BACKEND="ollama"` e o `streamlit run` na mesma sessão de terminal |

A notebook `notebooks/01_eda.ipynb` já foi executada (outputs salvos) — pode só abrir e ler,
ou rodar de novo (`jupyter notebook` / VS Code / Colab).

## Onde cada requisito do enunciado é atendido

| Requisito do enunciado | Onde |
|---|---|
| Arquitetura da solução | Este README, seção "Arquitetura" |
| Arquitetura técnica de implantação industrial | Seção "Arquitetura técnica de implantação industrial" |
| Tratamento dos documentos fornecidos | `src/document_store.py` (chunking + TF-IDF + ingestão incremental) |
| Modelo de linguagem para auxiliar na correção | `src/llm_client.py` + `src/rag_engine.py` |
| Só responder o que tem documento (recusa) | `RAGEngine.generate_instruction` — GATE 1 e GATE 2 |
| Apresentação visual (dashboard/gráficos/chat) | `app/dashboard.py` |
| Tipo de defeito / quantidade / frequência / contexto | `SimilarityEngine.analyze_event` |
| Novos documentos orientativos via interação | `DocumentStore.add_document` + seção 4 do dashboard (upload .txt/.pdf) |
| Chat de interação com o usuário | `app/dashboard.py` seção 3 (`st.chat_input`/`st.chat_message`) |
| Histórico de eventos (seta bidirecional "database" do diagrama) | `src/event_log.py` (SQLite) + seção 5 do dashboard |
| Demonstração com dados de teste | `tests/test_scenarios.py` (IDs fixos e reprodutíveis) |

## Limitações conhecidas e próximos passos

- `StubLLMClient` é extrativo/determinístico, não um LLM de verdade — ativar o real é
  `LLM_BACKEND=ollama` + `ollama pull qwen2.5:0.5b` na máquina que roda o projeto (não
  testado ao vivo neste ambiente de prototipagem por bloqueio de rede -- ver "Arquitetura
  técnica de implantação industrial").
- k-NN com voto majoritário simples é sensível em regiões onde duas famílias se
  sobrepõem (ver "lote antigo" na EDA, Seção 4) — próximo passo natural é ponderar o voto
  pelo inverso da distância, ou investigar a causa da diferença entre lotes de coleta.
- TF-IDF é suficiente para 6 documentos; não escala indefinidamente — migrar para
  embeddings neurais (sentence-transformers) + Chroma/Qdrant se a base documental crescer
  muito ou passar a ter mais sobreposição de vocabulário entre categorias.
- `EventLog` grava em SQLite local (arquivo `data/eventos_analisados.db`) — suficiente
  pra demonstrar o fechamento do ciclo (histórico cresce com o uso), mas num ambiente
  multi-usuário de verdade isso viraria Postgres/um serviço de banco compartilhado.
- Diferencial não implementado por prioridade de prazo: API própria (FastAPI) e deploy
  containerizado (Docker) — a interface de `pipeline.analyze_new_event()` já foi desenhada
  pensando em virar endpoint de API sem refatoração. Bancos de Dados **já é implementado**
  (SQLite via `event_log.py`).

## Versões

- **v0.1.0** — pipeline completo (similaridade + RAG + recusa + dashboard), sem
  persistência de evento, chat como caixa de texto única, cadastro de documento por
  colar texto.
- **v0.2.0** — fecha a seta "database" do diagrama (histórico de eventos em SQLite),
  chat de verdade (`st.chat_input`/`st.chat_message`), upload de arquivo (.txt/.pdf)
  pra novo documento orientativo.
- **v0.3.0** — troca de LLM real vira variável de ambiente (`LLM_BACKEND`), modelo local
  padrão passa a ser o menor prático (`qwen2.5:0.5b`) em vez de um modelo grande de 14B só
  citado em documentação -- prioriza o que dá pra rodar/testar de fato sobre o que parece
  melhor no papel.
- **v0.4.0** — guia "Como rodar" reescrito para Windows passo a passo (pré-requisitos,
  obtenção do código, dependências, dados, validação, execução, ativação opcional do
  Ollama), com seção de problemas comuns cobrindo os erros mais frequentes de instalação.
