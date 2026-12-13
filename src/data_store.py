from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import duckdb
import pandas as pd


FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|VACUUM|PRAGMA"
    r"|COPY|INSTALL|LOAD|EXPORT|IMPORT|SET|RESET|CALL|CHECKPOINT|TRUNCATE)\b",
    re.I,
)


def _safe_table_name(table_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", table_name).strip("_") or "dados"


class DataStore:
    """DuckDB-backed data store with read-only query helpers.

    After the data is loaded, call ``lock()``: the database is reopened with
    ``read_only=True`` (an in-memory database is first copied to a temporary file),
    so any write fails in DuckDB itself. Access to external files is disabled and
    the configuration is locked, so user SQL cannot read the filesystem
    (``read_csv('/etc/passwd')``) or re-enable that access.
    """

    def __init__(self, db_path: str | Path = ":memory:"):
        self.db_path = str(db_path)
        self.connection = duckdb.connect(self.db_path)
        self.locked = False
        self._readonly_file: str | None = None

    @classmethod
    def from_parquet(cls, path: str | Path, table_name: str = "dados") -> "DataStore":
        store = cls()
        table_name = _safe_table_name(table_name)
        store.connection.execute(
            f'CREATE TABLE "{table_name}" AS SELECT * FROM read_parquet(?)', [str(path)]
        )
        store.lock()
        return store

    def load_dataframe(self, dataframe: pd.DataFrame, table_name: str = "dados") -> str:
        if self.locked:
            raise RuntimeError("DataStore bloqueado: não é possível carregar novas tabelas.")
        table_name = _safe_table_name(table_name)
        self.connection.register("_incoming_df", dataframe)
        try:
            self.connection.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM _incoming_df')
        finally:
            self.connection.unregister("_incoming_df")
        return table_name

    def lock(self) -> None:
        if self.locked:
            return
        if self.db_path == ":memory:":
            # Copia o banco para um arquivo temporário e reabre somente leitura:
            # qualquer escrita passa a falhar no próprio DuckDB.
            fd, path = tempfile.mkstemp(prefix="bi_agent_", suffix=".duckdb")
            os.close(fd)
            os.unlink(path)  # o DuckDB precisa criar o arquivo
            self.connection.execute("ATTACH ? AS ro_copy", [path])
            self.connection.execute("COPY FROM DATABASE memory TO ro_copy")
            self.connection.execute("DETACH ro_copy")
            self._readonly_file = path
            self.db_path = path
        self.connection.close()
        self.connection = duckdb.connect(self.db_path, read_only=True)
        self.connection.execute("SET enable_external_access = false")
        self.connection.execute("SET lock_configuration = true")
        self.locked = True

    def execute_readonly(self, sql: str) -> pd.DataFrame:
        sql = sql.strip()
        if not sql:
            raise ValueError("SQL vazio.")
        if FORBIDDEN.search(sql):
            raise ValueError("Apenas consultas de leitura (SELECT/WITH) são permitidas.")
        if not re.match(r"^(SELECT|WITH)\b", sql, re.I):
            raise ValueError("Use uma consulta SELECT ou WITH.")
        # Um cursor por consulta: a conexão é compartilhada entre sessões do Streamlit.
        with self.connection.cursor() as cursor:
            return cursor.execute(sql).df()

    def execute_params(self, sql: str, params: list | None = None) -> pd.DataFrame:
        """Executa SQL gerada pelo próprio agente, com valores passados como parâmetros.

        Uso interno: a SQL vem de `Knowledge` (identificadores do dicionário), não do usuário.
        A conexão continua bloqueada para acesso externo.
        """
        if not re.match(r"^(SELECT|WITH)\b", sql.strip(), re.I):
            raise ValueError("Use uma consulta SELECT ou WITH.")
        with self.connection.cursor() as cursor:
            return cursor.execute(sql, params or []).df()

    def inspect(self, table_name: str) -> dict:
        with self.connection.cursor() as cursor:
            tables = cursor.execute(
                "SELECT table_name FROM information_schema.tables ORDER BY table_name"
            ).df()
            if table_name not in tables["table_name"].tolist():
                raise ValueError(f"Tabela '{table_name}' não encontrada.")
            schema = cursor.execute(f'DESCRIBE "{table_name}"').df()
            preview = cursor.execute(f'SELECT * FROM "{table_name}" LIMIT 5').df()
        return {"schema": schema, "preview": preview}

    def close(self) -> None:
        self.connection.close()
        if self._readonly_file:
            for leftover in (self._readonly_file, self._readonly_file + ".wal"):
                if os.path.exists(leftover):
                    os.unlink(leftover)
            self._readonly_file = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
