import json
from pathlib import Path

from src.data_processing import load_dataset, get_fault_events
from src.similarity_engine import SimilarityEngine
from src.document_store import DocumentStore
from src.rag_engine import RAGEngine
from src.pipeline import analyze_new_event
from src.event_log import EventLog

CSV_PATH = "data/banner.csv"
DOCS_FOLDER = "docs/fault_docs_txt"
EVENT_LOG_PATH = "data/eventos_analisados.db"

CASO_1_ID = 112534
CASO_2_ID = 21693
CASO_3_ID = 1778

def main():
    df = load_dataset(CSV_PATH)

    faults = get_fault_events(df)
    faults_treino = faults[~faults["id"].isin({CASO_1_ID, CASO_2_ID, CASO_3_ID})]

    engine = SimilarityEngine().fit(faults_treino)
    doc_store = DocumentStore()
    doc_store.load_folder(DOCS_FOLDER)
    rag = RAGEngine(doc_store)
    event_log = EventLog(EVENT_LOG_PATH)

    casos = [
        ("CASO 1 - falha COM documento (cocked_rotor)", CASO_1_ID),
        ("CASO 2 - falha SEM documento (eccentric_rotor)", CASO_2_ID),
        ("CASO 3 - estado operacional (normal)", CASO_3_ID),
        ("CASO EXTRA - insight: operador diz cocked_rotor, sensor discorda (id 36491, lote antigo)", 36491),
    ]

    for nome, evt_id in casos:
        evento = df[df["id"] == evt_id].iloc[0].to_dict()
        resultado = analyze_new_event(evento, engine, rag, event_log=event_log)
        print("=" * 78)
        print(nome, f"(id={evt_id})")
        print("=" * 78)
        print(json.dumps(resultado, indent=2, ensure_ascii=False, default=str))
        print()

    print(f"{event_log.total_registrado()} evento(s) no log persistente ({EVENT_LOG_PATH})")

if __name__ == "__main__":
    main()
