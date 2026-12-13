"""Exporta a tabela abt_fiel do loyalty-predict para data/abt_fiel.parquet.

Uso:
    python scripts/export_abt_fiel.py [caminho/para/database.db]

O caminho também pode ser definido pela variável de ambiente ABT_FIEL_DB.
"""
from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd

DEFAULT_DB = Path("/home/sabrina/Documents/projetos/loyalty-predict/data/analytics/database.db")
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "abt_fiel.parquet"

DATE_COLUMNS = ["dtRef"]
TEXT_COLUMNS = ["idCliente", "descLifeCycleAtual", "descLifeCycleD28"]


def convert_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if col in DATE_COLUMNS:
            df[col] = pd.to_datetime(df[col], errors="coerce")
        elif col in TEXT_COLUMNS:
            df[col] = df[col].replace("", pd.NA).astype("string")
        else:
            df[col] = pd.to_numeric(df[col].replace("", pd.NA), errors="coerce")
    return df


def main() -> None:
    db_path = Path(sys.argv[1] if len(sys.argv) > 1 else os.getenv("ABT_FIEL_DB", DEFAULT_DB))
    if not db_path.exists():
        raise SystemExit(f"Banco não encontrado: {db_path}")

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        raw = pd.read_sql_query("SELECT * FROM abt_fiel", conn)

    df = convert_types(raw)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT, index=False)
    print(f"{len(df):,} linhas x {len(df.columns)} colunas salvas em {OUTPUT}")


if __name__ == "__main__":
    main()
