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
from src.pipeline import analyze_new_event
from src.fault_taxonomy import DOCUMENTED_FAULT_FAMILIES, UNDOCUMENTED_FAULT_FAMILIES

CSV_PATH = "data/banner.csv"
DOCS_FOLDER = "docs/fault_docs_txt"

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
    return df, engine, doc_store, rag

df, engine, doc_store, rag = carregar_pipeline()

st.title("Manutenção Prescritiva -- Painel de Análise")
st.caption("SENAI SC · Processo Seletivo 02198/2026 · Desenvolvedor Full Stack Pleno (IA e Python)")

col_entrada, col_saida = st.columns([1, 1.4])

with col_entrada:
    st.subheader("1. Evento de entrada")
    modo = st.radio("Fonte do evento", ["Caso de teste pronto", "Colar JSON manualmente"], horizontal=True)

    if modo == "Caso de teste pronto":
        nome_caso = st.selectbox("Escolha um caso", list(CASOS_TESTE.keys()))
        evt_id = CASOS_TESTE[nome_caso]
        evento = df[df["id"] == evt_id].iloc[0].to_dict()
        st.json({k: v for k, v in evento.items() if k in
                 ["id", "created_at", "fault", "rpm", "z_rms_velocity_mm_s", "x_rms_velocity_mm_s"]})
    else:
        raw = st.text_area("JSON do evento (mesmo formato do enunciado)", height=200,
                            placeholder='{"id": 999, "fault": "cocked_rotor", "rpm": 2000.0, ...}')
        evento = None
        if raw.strip():
            try:
                evento = json.loads(raw)
            except json.JSONDecodeError as e:
                st.error(f"JSON inválido: {e}")

    pergunta = st.text_input("Pergunta livre pro chat (opcional -- em branco usa a pergunta padrão)")
    rodar = st.button("Analisar evento", type="primary", use_container_width=True)

with col_saida:
    st.subheader("2. Saída da solução")
    if rodar and evento:
        resultado = analyze_new_event(evento, engine, rag, pergunta_usuario=pergunta or None)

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
    elif rodar and not evento:
        st.warning("Cole um JSON válido antes de analisar.")
    else:
        st.caption("Escolha um evento e clique em **Analisar evento**.")

st.divider()

st.subheader("3. Cadastrar novo documento orientativo")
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
    novo_texto = st.text_area("Conteúdo (texto simples)", height=120)

if st.button("Cadastrar documento"):
    if novo_texto.strip() and novo_titulo.strip():
        doc_store.add_document(doc_id=f"user_{novo_titulo[:20]}", doc_title=novo_titulo,
                                raw_text=novo_texto, fault_families=[nova_familia])
        st.success(f"Documento cadastrado para '{nova_familia}'. Rode a análise de novo -- a recusa deve virar resposta.")
    else:
        st.warning("Preencha título e conteúdo.")

st.divider()
with st.expander("Sobre a documentação hoje disponível"):
    st.write("**Famílias COM documento:**", sorted(DOCUMENTED_FAULT_FAMILIES))
    st.write("**Famílias SEM documento (recusa esperada):**", sorted(UNDOCUMENTED_FAULT_FAMILIES))
