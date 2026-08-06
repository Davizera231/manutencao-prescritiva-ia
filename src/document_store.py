from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

@dataclass
class Chunk:
    doc_id: str
    doc_title: str
    fault_families: list
    text: str

DOC_FAULT_MAP = {
    "Doc1.txt": (["rolamento_inner", "rolamento_outer", "rolamento_ball", "rolamento_combination"],
                 "Procedimento para Diagnóstico e Correção de Problemas em Rolamentos"),
    "Doc2.txt": (["desalinhado"], "Procedimento para Correção de Desalinhamento em Motor Elétrico"),
    "Doc3.txt": (["desbalanceado"], "Procedimento para Correção de Desbalanceamento em Máquinas Rotativas"),
    "Doc4.txt": (["correia"], "Procedimento para Diagnóstico e Correção de Problemas em Sistemas de Transmissão por Correias"),
    "Doc5.txt": (["polia"], "Procedimento para Diagnóstico e Correção de Problemas em Polias de Sistemas Rotativos"),
    "Doc6.txt": (["cocked_rotor"], "Procedimento para Diagnóstico e Correção de Problemas de Rotor Inclinado (Cocked Rotor)"),
}

_ROLAMENTO_SUBTYPE_KEYWORDS = [
    (["pista externa", "outer race", "bpfo"], "rolamento_outer"),
    (["pista interna", "inner race", "bpfi"], "rolamento_inner"),
    (["elementos rolantes", "ball/roller", "bsf"], "rolamento_ball"),
]

def _split_into_chunks(raw_text: str) -> list:
    parts = re.split(r"\n(?=\d+\.\s|\d+\.\d+\s)", raw_text)
    chunks = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) > 800:
            for sub in re.split(r"\n\s*\n", p):
                sub = sub.strip()
                if sub:
                    chunks.append(sub)
        else:
            chunks.append(p)
    return chunks

def _families_for_chunk(doc_families: list, chunk_text: str) -> list:
    if len(doc_families) == 1:
        return doc_families
    lowered = chunk_text.lower()
    for keywords, family in _ROLAMENTO_SUBTYPE_KEYWORDS:
        if any(kw in lowered for kw in keywords):
            return [family]
    return doc_families

class DocumentStore:
    def __init__(self):
        self.chunks: list = []
        self.vectorizer: TfidfVectorizer | None = None
        self._matrix = None

    def add_document(self, doc_id: str, doc_title: str, raw_text: str, fault_families: list):
        for chunk_text in _split_into_chunks(raw_text):
            families = _families_for_chunk(fault_families, chunk_text)
            self.chunks.append(Chunk(doc_id=doc_id, doc_title=doc_title, fault_families=families, text=chunk_text))
        self._reindex()

    def load_folder(self, folder):
        folder = Path(folder)
        for fname, (families, title) in DOC_FAULT_MAP.items():
            fpath = folder / fname
            if not fpath.exists():
                continue
            raw = fpath.read_text(encoding="utf-8")
            doc_id = fname.replace(".txt", "")
            for chunk_text in _split_into_chunks(raw):
                chunk_families = _families_for_chunk(families, chunk_text)
                self.chunks.append(Chunk(doc_id=doc_id, doc_title=title, fault_families=chunk_families, text=chunk_text))
        self._reindex()

    def _reindex(self):
        if not self.chunks:
            return
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self._matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    def retrieve(self, query: str, top_k: int = 3) -> list:
        if not self.chunks or self.vectorizer is None:
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._matrix)[0]
        ranked_idx = sims.argsort()[::-1][:top_k]
        return [
            {"score": float(sims[i]), "doc_id": self.chunks[i].doc_id,
             "doc_title": self.chunks[i].doc_title, "fault_families": self.chunks[i].fault_families,
             "text": self.chunks[i].text}
            for i in ranked_idx
        ]

    def retrieve_for_family(self, family: str, query: str, top_k: int = 3) -> list:
        candidatos = [(i, c) for i, c in enumerate(self.chunks) if family in c.fault_families]
        if not candidatos or self.vectorizer is None:
            return []
        idxs = [i for i, _ in candidatos]
        sub_matrix = self._matrix[idxs]
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, sub_matrix)[0]
        order = sims.argsort()[::-1][:top_k]
        return [
            {"score": float(sims[pos]), "doc_id": candidatos[pos][1].doc_id,
             "doc_title": candidatos[pos][1].doc_title, "fault_families": candidatos[pos][1].fault_families,
             "text": candidatos[pos][1].text}
            for pos in order
        ]

    def has_any_doc_for_family(self, family: str) -> bool:
        return any(family in c.fault_families for c in self.chunks)
