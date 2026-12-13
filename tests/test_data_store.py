import pandas as pd
import pytest

from src.data_store import DataStore
from src.reference_data import REFERENCE_PATH, TABLE_NAME, open_reference_store


@pytest.fixture
def small_store():
    store = DataStore()
    store.load_dataframe(
        pd.DataFrame({"cat": ["a", "b", "a"], "valor": [1, 2, 3], "texto": ["x-y", "z", "w"]}),
        "t",
    )
    store.lock()
    yield store
    store.close()


def test_select(small_store):
    result = small_store.execute_readonly("SELECT cat, sum(valor) AS total FROM t GROUP BY ALL ORDER BY cat")
    assert result["total"].tolist() == [4, 2]


def test_replace_function_allowed(small_store):
    result = small_store.execute_readonly("SELECT replace(texto, '-', '') AS r FROM t LIMIT 1")
    assert result["r"].iloc[0] == "xy"


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE t",
        "COPY t TO 'saida.csv'",
        "INSTALL httpfs",
        "LOAD httpfs",
        "SET enable_external_access = true",
        "SELECT 1; DELETE FROM t",
        "PRAGMA database_list",
        "",
    ],
)
def test_forbidden(small_store, sql):
    with pytest.raises(ValueError):
        small_store.execute_readonly(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM read_text('/etc/hostname')",
        "SELECT * FROM '/etc/passwd'",
    ],
)
def test_external_access_blocked(small_store, sql):
    with pytest.raises(Exception):
        small_store.execute_readonly(sql)


def test_load_after_lock_fails(small_store):
    with pytest.raises(RuntimeError):
        small_store.load_dataframe(pd.DataFrame({"a": [1]}), "outra")


def test_inspect(small_store):
    info = small_store.inspect("t")
    assert info["schema"]["column_name"].tolist() == ["cat", "valor", "texto"]
    assert len(info["preview"]) == 3
    with pytest.raises(ValueError):
        small_store.inspect("nao_existe")


@pytest.mark.skipif(not REFERENCE_PATH.exists(), reason="data/abt_fiel.parquet não gerado")
def test_reference_store():
    store = open_reference_store()
    try:
        result = store.execute_readonly(f'SELECT dtRef, descLifeCycleAtual FROM "{TABLE_NAME}" LIMIT 5')
        assert pd.api.types.is_datetime64_any_dtype(result["dtRef"])
        monthly = store.execute_readonly(
            f"SELECT date_trunc('month', dtRef) AS m, count(*) AS n FROM {TABLE_NAME} GROUP BY 1"
        )
        assert monthly["n"].sum() == len(pd.read_parquet(REFERENCE_PATH))
    finally:
        store.close()


def test_reference_store_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_reference_store(tmp_path / "nao_existe.parquet")


@pytest.mark.parametrize(
    "sql",
    ["DELETE FROM t", "UPDATE t SET valor = 0", "INSERT INTO t VALUES ('c', 9, 'q')",
     "CREATE TABLE outra (a INT)", "DROP TABLE t"],
)
def test_locked_store_is_read_only_in_duckdb(small_store, sql):
    """Mesmo sem passar pelos filtros de texto, o DuckDB recusa escrita."""
    with pytest.raises(Exception, match="(?i)read-only|cannot execute"):
        small_store.connection.execute(sql)
    assert small_store.execute_readonly("SELECT count(*) AS n FROM t")["n"].iloc[0] == 3


def test_temporary_file_removed_on_close():
    import os

    store = DataStore()
    store.load_dataframe(pd.DataFrame({"a": [1]}), "t")
    store.lock()
    path = store.db_path
    assert os.path.exists(path)
    store.close()
    assert not os.path.exists(path)
