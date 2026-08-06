from __future__ import annotations

from .fault_taxonomy import DOCUMENTED_FAULT_FAMILIES
from .document_store import DocumentStore
from .llm_client import LLMClient, get_default_client

SYSTEM_PROMPT = (
    "Você é um assistente de manutenção prescritiva industrial. Responda "
    "SOMENTE com base nos trechos de documento fornecidos no contexto. Nunca "
    "invente causa, passo de correção ou número que não esteja no texto "
    "fornecido. Se o trecho fornecido não for suficiente para responder com "
    "segurança, diga isso explicitamente em vez de completar com "
    "conhecimento geral."
)

REFUSAL_MESSAGE = (
    'Não há documentação registrada para o problema "{family}" na base de '
    "conhecimento atual. Recomendamos que um técnico cadastre um novo "
    "documento orientativo para esse tipo de evento antes de prosseguir com "
    "a correção."
)

MIN_RETRIEVAL_SCORE = 0.08

class RAGEngine:
    def __init__(self, doc_store: DocumentStore, llm_client: LLMClient = None):
        self.doc_store = doc_store
        self.llm_client = llm_client or get_default_client()

    def generate_instruction(self, fault_family: str, pergunta_usuario: str = None) -> dict:
        if fault_family not in DOCUMENTED_FAULT_FAMILIES:
            return {
                "status": "sem_documentacao",
                "resposta": REFUSAL_MESSAGE.format(family=fault_family),
                "fontes": [],
            }

        query = pergunta_usuario or f"procedimento de correção passos caso ajuste {fault_family.replace('_', ' ')}"
        trechos = self.doc_store.retrieve_for_family(fault_family, query, top_k=3)

        if not trechos or trechos[0]["score"] < MIN_RETRIEVAL_SCORE:
            doc_id = trechos[0]["doc_id"] if trechos else "desconhecido"
            return {
                "status": "recuperacao_fraca",
                "resposta": (
                    f'Localizamos documentação para "{fault_family}", mas não foi possível identificar '
                    f"com confiança suficiente a seção relevante (score {trechos[0]['score']:.3f} < "
                    f"limiar {MIN_RETRIEVAL_SCORE}). Recomenda-se revisão manual do documento {doc_id}."
                ),
                "fontes": trechos,
            }

        contexto_texto = "\n\n".join(f"[Fonte: {t['doc_title']}]\n{t['text']}" for t in trechos)
        resposta = self.llm_client.generate(SYSTEM_PROMPT, contexto_texto, query)

        return {
            "status": "ok",
            "resposta": resposta,
            "fontes": [
                {"doc_id": t["doc_id"], "doc_title": t["doc_title"], "score": round(t["score"], 3)}
                for t in trechos
            ],
        }
