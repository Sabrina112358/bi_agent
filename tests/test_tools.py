import pandas as pd

from src.tools import calculate_metric, create_aggregation, find_columns, infer_operation


def test_calculate_metric():
    df = pd.DataFrame({"vendas": [10, 20, 30]})
    assert calculate_metric(df, "vendas", "sum") == 60
    assert calculate_metric(df, "vendas", "average") == 20


def test_create_aggregation():
    df = pd.DataFrame({"regiao": ["Sul", "Sul", "Norte"], "vendas": [10, 20, 30]})
    result = create_aggregation(df, "vendas", "regiao", "sum")
    assert result.set_index("regiao").loc["Sul", "vendas"] == 30


def test_find_columns():
    df = pd.DataFrame({"regiao": ["Sul", "Norte"], "vendas": [10, 20]})
    metric, dimension = find_columns(df, "Qual o total de vendas por região?")
    assert metric == "vendas"
    assert dimension == "regiao"


def test_infer_operation():
    assert infer_operation("Qual a média das vendas?") == "average"


def test_infer_operation_quantos_is_not_row_count():
    assert infer_operation("Quantas transações no total?") == "sum"
    assert infer_operation("Quantos dias sem atividade?", default="average") == "average"
    assert infer_operation("Qual a contagem de registros?") == "count"
