from __future__ import annotations
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

from .data_processing import FEATURE_COLUMNS

class SimilarityEngine:
    def __init__(self, feature_columns: list[str] = None, k_default: int = 15):
        self.feature_columns = feature_columns or FEATURE_COLUMNS
        self.k_default = k_default
        self.scaler = StandardScaler()
        self.nn: NearestNeighbors | None = None
        self.train_df: pd.DataFrame | None = None

    def fit(self, df_faults: pd.DataFrame) -> "SimilarityEngine":
        self.train_df = df_faults.reset_index(drop=True)
        X = self.scaler.fit_transform(self.train_df[self.feature_columns])
        self.nn = NearestNeighbors(metric="euclidean")
        self.nn.fit(X)
        return self

    def analyze_event(self, event: dict, k: int | None = None) -> dict:
        if self.nn is None:
            raise RuntimeError("Chame .fit() antes de .analyze_event().")
        k = min(k or self.k_default, len(self.train_df))

        x = pd.DataFrame([{c: event.get(c) for c in self.feature_columns}])
        if x.isnull().any(axis=None):
            faltando = x.columns[x.isnull().any()].tolist()
            raise ValueError(f"Evento sem as features obrigatórias: {faltando}")

        x_scaled = self.scaler.transform(x)
        distances, indices = self.nn.kneighbors(x_scaled, n_neighbors=k)
        neighbors = self.train_df.iloc[indices[0]].copy()
        neighbors["distancia"] = distances[0]

        family_counts = neighbors["fault_family"].value_counts()
        tipo_defeito = family_counts.index[0]
        confianca = float(family_counts.iloc[0] / len(neighbors))
        matched = neighbors[neighbors["fault_family"] == tipo_defeito]

        freq_semanal = (
            matched.set_index("created_at").resample("W").size()
            if len(matched) else pd.Series(dtype=int)
        )

        return {
            "tipo_defeito": tipo_defeito,
            "confianca_vizinhanca": round(confianca, 3),
            "documentado": bool(matched["fault_documented"].iloc[0]) if len(matched) else None,
            "quantidade_ocorrencias_historico_total": int((self.train_df["fault_family"] == tipo_defeito).sum()),
            "quantidade_ocorrencias_entre_vizinhos": int(len(matched)),
            "frequencia_semanal_vizinhos": {str(idx.date()): int(v) for idx, v in freq_semanal.items()},
            "primeira_ocorrencia": str(matched["created_at"].min()) if len(matched) else None,
            "ultima_ocorrencia": str(matched["created_at"].max()) if len(matched) else None,
            "contexto_operacional": {
                "rpm_medio_vizinhos": round(float(matched["rpm"].mean()), 1) if len(matched) else None,
                "temperatura_media_c_vizinhos": round(float(matched["temperature_c"].mean()), 2) if len(matched) else None,
            },
            "vizinhos_mais_proximos": [
                {"id": int(r.id), "fault_raw": r.fault, "family": r.fault_family,
                 "distancia": round(float(r.distancia), 4), "created_at": str(r.created_at)}
                for r in neighbors.head(5).itertuples()
            ],
        }
