from __future__ import annotations
import sqlite3
import json
import datetime
from pathlib import Path


class EventLog:
    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS eventos_analisados ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "evento_id TEXT, "
                "analisado_em TEXT, "
                "rotulo_operador TEXT, "
                "tipo_defeito TEXT, "
                "status TEXT, "
                "confianca REAL, "
                "instrucoes_solucao TEXT, "
                "resultado_completo TEXT)"
            )

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def registrar(self, evento: dict, resultado: dict) -> int:
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO eventos_analisados "
                "(evento_id, analisado_em, rotulo_operador, tipo_defeito, status, confianca, instrucoes_solucao, resultado_completo) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(evento.get("id", "")),
                    datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    evento.get("fault"),
                    resultado.get("tipo_defeito"),
                    resultado.get("status"),
                    resultado.get("confianca_deteccao"),
                    resultado.get("instrucoes_solucao") or resultado.get("detalhe"),
                    json.dumps(resultado, ensure_ascii=False, default=str),
                ),
            )
            return cur.lastrowid

    def listar_recentes(self, limit: int = 20) -> list[dict]:
        with self._connect() as con:
            con.row_factory = sqlite3.Row
            cur = con.execute(
                "SELECT id, evento_id, analisado_em, rotulo_operador, tipo_defeito, status, confianca "
                "FROM eventos_analisados ORDER BY id DESC LIMIT ?",
                (limit,),
            )
            return [dict(r) for r in cur.fetchall()]

    def total_registrado(self) -> int:
        with self._connect() as con:
            return con.execute("SELECT COUNT(*) FROM eventos_analisados").fetchone()[0]
