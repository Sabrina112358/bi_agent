import pandas as pd
import pytest

from src.agent import BusinessAgent
from src.knowledge import Knowledge
from src.reference_data import REFERENCE_PATH, TABLE_NAME, open_reference_store

pytestmark = pytest.mark.skipif(not REFERENCE_PATH.exists(), reason="data/abt_fiel.parquet não gerado")


@pytest.fixture(scope="module")
def df():
    return pd.read_parquet(REFERENCE_PATH)


@pytest.fixture(scope="module")
def knowledge():
    return Knowledge.load()


@pytest.fixture(scope="module")
def store():
    s = open_reference_store()
    yield s
    s.close()


@pytest.fixture(scope="module")
def agent(df, store, knowledge):
    return BusinessAgent(df, TABLE_NAME, store=store, knowledge=knowledge)


def interpret(knowledge, df, question):
    spec = knowledge.interpret(question, df.columns.tolist()).spec
    if spec is None:
        return None
    return (
        spec.metric.id,
        spec.operation,
        spec.dimension.label if spec.dimension else None,
        [(f.sql, f.valores) for f in spec.filters],
    )


def test_dictionary_matches_data(knowledge, df):
    assert knowledge.validate(df.columns.tolist()) == []


def test_column_types_match_data(knowledge, df):
    for column, entry in knowledge.columns.items():
        is_numeric = pd.api.types.is_numeric_dtype(df[column])
        assert (entry["tipo"] in ("numerica", "flag")) == is_numeric, column


def test_lifecycle_values_cover_data(knowledge, df):
    values = set(knowledge.lifecycle_values())
    observed = set(df["descLifeCycleAtual"].dropna()) | set(df["descLifeCycleD28"].dropna())
    assert observed <= values


@pytest.mark.parametrize("metric_id", list(Knowledge.load().metrics))
def test_every_catalog_metric_runs(metric_id, knowledge, store, df):
    from src.knowledge import QuerySpec

    metric = knowledge.metrics[metric_id]
    spec = QuerySpec(metric=metric, operation=metric.effective_operation(None),
                     dimension=knowledge.dimensions["fase_atual"])
    for sql, params in (spec.total_query(TABLE_NAME), spec.grouped_query(TABLE_NAME)):
        assert not store.execute_params(sql, params).empty


def test_longest_column_wins(knowledge, df):
    # Antes: "qtdTransacoesVidaD7" era resolvido como qtdTransacoesVida.
    assert interpret(knowledge, df, "Qual a média de qtdTransacoesVidaD7?")[0] == "qtdTransacoesVidaD7"


@pytest.mark.parametrize(
    "question, metric",
    [
        ("Quais os pontos líquidos?", "pontos_liquidos"),
        ("Qual o saldo de pontos?", "pontos_liquidos"),
        ("Qual a taxa de fidelização?", "taxa_fidelizacao"),
        ("Quantos clientes temos?", "clientes"),
        ("Quantos turistas existem?", "clientes"),
        ("Quantos dias sem atividade em cursos?", "dias_desde_ultima_atividade"),
        ("Quantas safras existem?", "datas_referencia"),
        ("Quantas transações por cliente?", "transacoes_por_cliente"),
    ],
)
def test_catalog_synonyms(knowledge, df, question, metric):
    assert interpret(knowledge, df, question)[0] == metric


def test_unknown_metric(knowledge, df):
    assert interpret(knowledge, df, "Qual o faturamento?") is None


def test_explicit_column_beats_catalog_synonym(knowledge, df):
    assert interpret(knowledge, df, "Média de qtdTransacoesVida dos clientes")[0] == "qtdTransacoesVida"


def test_filters(knowledge, df):
    _, _, _, filters = interpret(knowledge, df, "Quantos clientes fiéis em 2025?")
    assert ('"descLifeCycleAtual"', ("02-Fiel",)) in filters
    assert ('year("dtRef")', (2025,)) in filters

    _, _, _, filters = interpret(knowledge, df, "Quantos turistas em março de 2025?")
    assert ("strftime(\"dtRef\", '%Y-%m')", ("2025-03",)) in filters

    _, _, _, filters = interpret(knowledge, df, "média de pontos líquidos dos curiosos d28")
    assert ('"descLifeCycleD28"', ("01-Curioso",)) in filters


def test_metric_terms_do_not_become_filters(knowledge, df):
    # "fiéis" faz parte do sinônimo "taxa de fieis": não deve filtrar a fase Fiel.
    assert interpret(knowledge, df, "Qual a taxa de fiéis?")[3] == []


def test_no_filter_uses_all_rows(agent, df):
    assert agent.ask("Quantos registros?")["value"] == len(df)
    assert agent.ask("Quantos clientes?")["value"] == df["idCliente"].nunique()


def test_dimensions(knowledge, df):
    assert interpret(knowledge, df, "Pontos líquidos por fase")[2] == "descLifeCycleAtual"
    assert interpret(knowledge, df, "Taxa de fidelização por mês")[2] == "mes"
    assert interpret(knowledge, df, "Qual o máximo de idadeDias?")[2] is None


def test_agent_values_match_pandas(agent, df):
    result = agent.ask("Quantos clientes fiéis em 2025?")
    expected = df[(df["descLifeCycleAtual"] == "02-Fiel") & (df["dtRef"].dt.year == 2025)]["idCliente"].nunique()
    assert result["value"] == expected
    assert "02-Fiel" in result["sql"]

    result = agent.ask("Pontos líquidos por fase")
    # qtdePontosNeg* já é negativo: saldo = Pos + Neg.
    by_phase = (df["qtdePontosPosVida"] + df["qtdePontosNegVida"]).groupby(df["descLifeCycleAtual"]).sum()
    data = result["data"].set_index("descLifeCycleAtual")["pontos_liquidos"]
    assert data.round(6).to_dict() == by_phase.round(6).to_dict()
    assert result["chart"] is not None


def test_agent_unknown_metric(agent):
    result = agent.ask("Qual o faturamento?")
    assert result["metric"] is None
    assert "Não reconheci" in result["answer"]


def test_negative_points_are_negative(df):
    # Premissa do saldo: fs_transacional.sql soma qtdePontos < 0 em qtdePontosNeg*.
    for col in ("qtdePontosNegVida", "qtdePontosNegD7", "qtdePontosNegD14", "qtdePontosNegD28", "qtdePontosNegD56"):
        assert (df[col].dropna() <= 0).all(), col


def test_net_points_is_pos_plus_neg(agent, df):
    result = agent.ask("Qual o saldo de pontos?")
    assert result["metric"] == "pontos_liquidos"
    assert result["value"] == pytest.approx((df["qtdePontosPosVida"] + df["qtdePontosNegVida"]).sum())


def test_reference_dates_metric(agent, df):
    assert agent.ask("Quantas safras?")["value"] == df["dtRef"].nunique()


def test_lost_phase_only_in_d28(df):
    # target.sql exclui 05-Perdido no dtRef; a fase só aparece em descLifeCycleD28.
    assert not (df["descLifeCycleAtual"] == "05-Perdido").any()
    assert (df["descLifeCycleD28"] == "05-Perdido").any()


def test_sample_has_at_most_two_snapshots_per_client(df):
    assert df.groupby("idCliente").size().max() <= 2


def test_quantos_uses_metric_default_aggregation(knowledge, df):
    # Antes: "quantos" virava count(...) e devolvia o número de linhas.
    metric, operation, _, _ = interpret(knowledge, df, "Quantos dias sem atividade em cursos?")
    assert (metric, operation) == ("dias_desde_ultima_atividade", "average")
    metric, operation, _, _ = interpret(knowledge, df, "Quantas transações na vida?")
    assert (metric, operation) == ("qtdTransacoesVida", "sum")
