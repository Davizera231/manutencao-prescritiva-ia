import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_processing import load_dataset, get_fault_events
from src.similarity_engine import SimilarityEngine
from src.document_store import DocumentStore
from src.rag_engine import RAGEngine
from src.event_log import EventLog
from src.pipeline import analyze_new_event
from src.fault_taxonomy import DOCUMENTED_FAULT_FAMILIES, UNDOCUMENTED_FAULT_FAMILIES

CSV_PATH = "data/banner.csv"
DOCS_FOLDER = "docs/fault_docs_txt"
EVENT_LOG_PATH = "data/eventos_analisados.db"

CASOS_TESTE = {
    "Caso 1 -- falha COM documento (cocked_rotor, id 112534)": 112534,
    "Caso 2 -- falha SEM documento (eccentric_rotor, id 21693)": 21693,
    "Caso 3 -- estado operacional (normal, id 1778)": 1778,
    "Caso extra -- sensor discorda do rótulo do operador (id 36491)": 36491,
}

st.set_page_config(page_title="Manutenção Prescritiva -- SENAI SC", layout="wide")


@st.cache_resource(show_spinner="Carregando dataset e treinando motor de similaridade...")
def carregar_pipeline():
    df = load_dataset(CSV_PATH)
    faults = get_fault_events(df)
    engine = SimilarityEngine().fit(faults)
    doc_store = DocumentStore()
    doc_store.load_folder(DOCS_FOLDER)
    rag = RAGEngine(doc_store)
    event_log = EventLog(EVENT_LOG_PATH)
    return df, engine, doc_store, rag, event_log


df, engine, doc_store, rag, event_log = carregar_pipeline()

st.session_state.setdefault("ultimo_resultado", None)
st.session_state.setdefault("ultimo_evento", None)
st.session_state.setdefault("chat_history", [])

st.title("Manutenção Prescritiva -- Painel de Análise")
st.caption("SENAI SC · Processo Seletivo 02198/2026 · Desenvolvedor Full Stack Pleno (IA e Python)")

col_entrada, col_saida = st.columns([1, 1.4])

with col_entrada:
    st.subheader("1. Evento de entrada")
    modo = st.radio("Fonte do evento", ["Caso de teste pronto", "Colar JSON manualmente"], horizontal=True)

    evento = None
    if modo == "Caso de teste pronto":
        nome_caso = st.selectbox("Escolha um caso", list(CASOS_TESTE.keys()))
        evt_id = CASOS_TESTE[nome_caso]
        evento = df[df["id"] == evt_id].iloc[0].to_dict()
        st.json({k: v for k, v in evento.items() if k in
                 ["id", "created_at", "fault", "rpm", "z_rms_velocity_mm_s", "x_rms_velocity_mm_s"]})
    else:
        raw = st.text_area("JSON do evento (mesmo formato do enunciado)", height=200,
                            placeholder='{"id": 999, "fault": "cocked_rotor", "rpm": 2000.0, ...}')
        if raw.strip():
            try:
                evento = json.loads(raw)
            except json.JSONDecodeError as e:
                st.error(f"JSON inválido: {e}")

    rodar = st.button("Analisar evento", type="primary", use_container_width=True)
    if rodar and evento:
        st.session_state["ultimo_resultado"] = analyze_new_event(evento, engine, rag, event_log=event_log)
        st.session_state["ultimo_evento"] = evento
        st.session_state["chat_history"] = []
    elif rodar and not evento:
        st.warning("Cole um JSON válido antes de analisar.")

with col_saida:
    st.subheader("2. Saída da solução")
    resultado = st.session_state["ultimo_resultado"]

    if resultado is None:
        st.caption("Escolha um evento e clique em **Analisar evento**.")
    else:
        status = resultado["status"]
        cor = {"ok": "green", "sem_documentacao": "orange", "recuperacao_fraca": "orange",
               "estado_operacional": "blue"}.get(status, "gray")
        st.markdown(f":{cor}[**status: {status}**]")

        if status == "estado_operacional":
            st.info(resultado["detalhe"])
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Tipo de defeito", resultado["tipo_defeito"])
            c2.metric("Confiança (vizinhança)", resultado["confianca_deteccao"])
            c3.metric("Ocorrências no histórico", resultado["quantidade_ocorrencias"]["historico_total"])

            st.markdown("**Instruções de solução**")
            if status == "ok":
                st.success(resultado["instrucoes_solucao"])
            else:
                st.warning(resultado["instrucoes_solucao"])

            if resultado["frequencia_ocorrencias"]:
                st.markdown("**Frequência de ocorrências (vizinhos mais próximos, por semana)**")
                freq_df = pd.DataFrame(
                    list(resultado["frequencia_ocorrencias"].items()), columns=["semana", "ocorrencias"]
                )
                st.bar_chart(freq_df.set_index("semana"))

            with st.expander("Contexto operacional"):
                st.json(resultado["contexto_operacional"])

            with st.expander("Evidência (vizinhos mais próximos + fontes documentais)"):
                st.json(resultado["evidencia"])

st.divider()
st.subheader("3. Chat sobre o evento analisado")

if resultado is None:
    st.caption("Analise um evento primeiro pra conversar sobre ele.")
else:
    for msg in st.session_state["chat_history"]:
        st.chat_message(msg["role"]).write(msg["content"])

    tipo_defeito_atual = resultado.get("tipo_defeito")
    prompt = st.chat_input(
        "Pergunte algo sobre esse defeito (ex.: quais as causas mais prováveis?)"
        if tipo_defeito_atual else "Evento é estado operacional -- nada a perguntar sobre correção"
    )
    if prompt:
        st.session_state["chat_history"].append({"role": "user", "content": prompt})
        st.chat_message("user").write(prompt)

        if tipo_defeito_atual:
            resposta_chat = rag.generate_instruction(tipo_defeito_atual, pergunta_usuario=prompt)
            texto_resposta = resposta_chat["resposta"]
        else:
            texto_resposta = "Esse evento foi classificado como estado operacional, não uma falha -- não há o que corrigir."

        st.session_state["chat_history"].append({"role": "assistant", "content": texto_resposta})
        st.chat_message("assistant").write(texto_resposta)

st.divider()
st.subheader("4. Cadastrar novo documento orientativo")
st.caption(
    "Simula o fluxo do diagrama (Ator → Novos Documentos Orientativos): cadastra na hora, "
    "sem reiniciar o app. Útil por exemplo para dar documentação a eccentric_rotor, ventoinha "
    "ou falta_fase (hoje sem cobertura -- ver EDA)."
)
col_a, col_b = st.columns([1, 1])
with col_a:
    nova_familia = st.selectbox("Família de falha que este documento cobre",
                                 sorted(UNDOCUMENTED_FAULT_FAMILIES) + ["(outra / nova)"])
    novo_titulo = st.text_input("Título do documento")
with col_b:
    arquivo = st.file_uploader("Arquivo (.txt ou .pdf)", type=["txt", "pdf"])

if st.button("Cadastrar documento"):
    conteudo = None
    if arquivo is not None:
        if arquivo.name.lower().endswith(".pdf"):
            try:
                from pypdf import PdfReader
                reader = PdfReader(arquivo)
                conteudo = "\n".join(page.extract_text() or "" for page in reader.pages)
            except Exception as e:
                st.error(f"Não consegui extrair texto do PDF: {e}")
        else:
            conteudo = arquivo.read().decode("utf-8", errors="ignore")

    if conteudo and conteudo.strip() and novo_titulo.strip():
        doc_store.add_document(doc_id=f"user_{novo_titulo[:20]}", doc_title=novo_titulo,
                                raw_text=conteudo, fault_families=[nova_familia])
        st.success(f"Documento cadastrado para '{nova_familia}'. Analise o evento de novo -- a recusa deve virar resposta.")
    else:
        st.warning("Escolha um arquivo (.txt/.pdf) e preencha o título.")

st.divider()
st.subheader("5. Eventos já analisados (histórico persistente)")
recentes = event_log.listar_recentes(limit=15)
if recentes:
    st.dataframe(pd.DataFrame(recentes), use_container_width=True, hide_index=True)
    st.caption(f"{event_log.total_registrado()} evento(s) registrado(s) em {EVENT_LOG_PATH} desde que o app existe.")
else:
    st.caption("Nenhum evento analisado ainda nesta base.")

with st.expander("Sobre a documentação hoje disponível"):
    st.write("**Famílias COM documento:**", sorted(DOCUMENTED_FAULT_FAMILIES))
    st.write("**Famílias SEM documento (recusa esperada):**", sorted(UNDOCUMENTED_FAULT_FAMILIES))
