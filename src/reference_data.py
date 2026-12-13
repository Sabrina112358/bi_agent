from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_store import DataStore

REFERENCE_PATH = Path(__file__).resolve().parent.parent / "data" / "abt_fiel.parquet"
TABLE_NAME = "abt_fiel"


def _check_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Base de referência não encontrada em {path}. "
            "Gere-a com: python scripts/export_abt_fiel.py"
        )


def load_reference_dataframe(path: str | Path = REFERENCE_PATH) -> pd.DataFrame:
    """Carrega a base de referência abt_fiel a partir do parquet local."""
    path = Path(path)
    _check_exists(path)
    return pd.read_parquet(path)


def open_reference_store(path: str | Path = REFERENCE_PATH, table_name: str = TABLE_NAME) -> DataStore:
    """Abre um DuckDB em memória com a base de referência, já bloqueado para leitura externa."""
    path = Path(path)
    _check_exists(path)
    return DataStore.from_parquet(path, table_name)
