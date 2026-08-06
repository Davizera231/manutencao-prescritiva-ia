from __future__ import annotations

from .fault_taxonomy import classify_fault
from .similarity_engine import SimilarityEngine
from .rag_engine import RAGEngine
from .event_log import EventLog


def analyze_new_event(event: dict, engine: SimilarityEngine, rag: RAGEngine,
                       pergunta_usuario: str = None, event_log: EventLog = None) -> dict:
    rotulo_operador = event.get("fault")
    classificacao_operador = classify_fault(rotulo_operador) if rotulo_operador else None

    if classificacao_operador and classificacao_operador["category"] == "estado_operacional":
        resultado = {
            "status": "estado_operacional",
            "tipo_defeito": None,
            "detalhe": f'Evento rotulado pelo operador como estado operacional "{classificacao_operador["family"]}", não uma falha.',
            "quantidade_ocorrencias": None,
            "frequencia_ocorrencias": None,
            "instrucoes_solucao": None,
            "evidencia": None,
        }
        if event_log is not None:
            event_log.registrar(event, resultado)
        return resultado

    resultado_similaridade = engine.analyze_event(event)
    tipo_defeito = resultado_similaridade["tipo_defeito"]

    resultado_rag = rag.generate_instruction(tipo_defeito, pergunta_usuario=pergunta_usuario)

    resultado = {
        "status": resultado_rag["status"],
        "tipo_defeito": tipo_defeito,
        "confianca_deteccao": resultado_similaridade["confianca_vizinhanca"],
        "rotulo_operador_original": rotulo_operador,
        "quantidade_ocorrencias": {
            "historico_total": resultado_similaridade["quantidade_ocorrencias_historico_total"],
            "entre_vizinhos_proximos": resultado_similaridade["quantidade_ocorrencias_entre_vizinhos"],
        },
        "frequencia_ocorrencias": resultado_similaridade["frequencia_semanal_vizinhos"],
        "distribuicao_temporal": {
            "primeira_ocorrencia": resultado_similaridade["primeira_ocorrencia"],
            "ultima_ocorrencia": resultado_similaridade["ultima_ocorrencia"],
        },
        "contexto_operacional": resultado_similaridade["contexto_operacional"],
        "instrucoes_solucao": resultado_rag["resposta"],
        "evidencia": {
            "vizinhos_mais_proximos": resultado_similaridade["vizinhos_mais_proximos"],
            "fontes_documentais": resultado_rag["fontes"],
        },
    }
    if event_log is not None:
        event_log.registrar(event, resultado)
    return resultado
