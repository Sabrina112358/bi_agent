import pandas as pd
import pytest

from src.agent import BusinessAgent
from src.reference_data import REFERENCE_PATH, load_reference_dataframe

pytestmark = pytest.mark.skipif(not REFERENCE_PATH.exists(), reason="data/abt_fiel.parquet não gerado")


@pytest.fixture(scope="module")
def df():
    return load_reference_dataframe()


def test_reference_types(df):
    for col in ("flFiel", "qtdTransacoesVida", "idadeDias"):
        assert pd.api.types.is_numeric_dtype(df[col])
    assert not pd.api.types.is_numeric_dtype(df["descLifeCycleAtual"])
    assert pd.api.types.is_datetime64_any_dtype(df["dtRef"])


def test_agent_on_reference(df):
    result = BusinessAgent(df, "abt_fiel").ask("Qual a média de qtdTransacoesVida por descLifeCycleAtual?")
    assert result["metric"] == "qtdTransacoesVida"
    assert result["dimension"] == "descLifeCycleAtual"
    assert result["operation"] == "average"


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_reference_dataframe(tmp_path / "nao_existe.parquet")
