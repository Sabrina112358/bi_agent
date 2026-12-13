from __future__ import annotations

import re
import unicodedata

import pandas as pd
import plotly.express as px


def normalize_text(text: str) -> str:
    """Minúsculas, sem acentos e com palavras separadas por um espaço, com espaço nas pontas.

    O espaço nas pontas permite procurar termos como palavras inteiras: `f" {termo} " in texto`.
    """
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return f" {text.strip()} "


def contains_term(normalized: str, term: str) -> bool:
    term = normalize_text(term).strip()
    return bool(term) and f" {term} " in normalized


def _longest_mentioned(columns: list[str], normalized: str) -> str | None:
    mentioned = [c for c in columns if contains_term(normalized, c)]
    return max(mentioned, key=len) if mentioned else None


def find_columns(dataframe: pd.DataFrame, question: str, fallback: bool = True) -> tuple[str | None, str | None]:
    """Infer a numeric metric and a categorical dimension from the question.

    Columns are matched as whole words (accents ignored), preferring the longest name, so
    "qtdTransacoesVidaD7" is not mistaken for "qtdTransacoesVida". With ``fallback=False``
    nothing is guessed when no column is mentioned.
    """
    numeric = dataframe.select_dtypes(include="number").columns.tolist()
    categorical = dataframe.select_dtypes(exclude="number").columns.tolist()

    normalized = normalize_text(question)
    mentioned_numeric = _longest_mentioned(numeric, normalized)
    mentioned_categorical = _longest_mentioned(categorical, normalized)

    if fallback:
        if mentioned_numeric is None and numeric:
            mentioned_numeric = numeric[0]
        if mentioned_categorical is None:
            candidates = [c for c in categorical if dataframe[c].nunique(dropna=True) <= 30]
            mentioned_categorical = candidates[0] if candidates else None
    return mentioned_numeric, mentioned_categorical


def calculate_metric(dataframe: pd.DataFrame, column: str, operation: str = "sum") -> float:
    if column not in dataframe.columns:
        raise ValueError(f"Coluna '{column}' não encontrada.")
    series = pd.to_numeric(dataframe[column], errors="coerce")
    operations = {
        "sum": series.sum,
        "average": series.mean,
        "media": series.mean,
        "max": series.max,
        "máximo": series.max,
        "min": series.min,
        "mínimo": series.min,
        "count": series.count,
        "median": series.median,
    }
    key = operation.lower()
    if key not in operations:
        raise ValueError("Operação válida: sum, average, max, min, count ou median.")
    value = operations[key]()
    return 0.0 if pd.isna(value) else float(value)


def create_aggregation(dataframe: pd.DataFrame, metric: str, dimension: str, operation: str = "sum") -> pd.DataFrame:
    if dimension not in dataframe.columns or metric not in dataframe.columns:
        raise ValueError("Métrica ou dimensão não encontrada.")
    numeric = pd.to_numeric(dataframe[metric], errors="coerce")
    temp = dataframe[[dimension]].copy()
    temp[metric] = numeric
    fn = {"sum": "sum", "average": "mean", "media": "mean", "max": "max", "min": "min", "count": "count", "median": "median"}.get(operation.lower(), "sum")
    return temp.groupby(dimension, dropna=False)[metric].agg(fn).reset_index().sort_values(metric, ascending=False)


def create_chart(dataframe: pd.DataFrame, x: str, y: str, title: str):
    return px.bar(dataframe, x=x, y=y, title=title, text_auto=".2s")


OPERATION_TERMS = [
    ("median", ("mediana", "median")),
    ("average", ("media", "medio", "average", "ticket medio")),
    ("max", ("maximo", "maior", "highest", "max")),
    ("min", ("minimo", "menor", "lowest", "min")),
    # "quantos/quantas" não entram aqui: pedem a quantidade da métrica ("quantas transações" = soma),
    # não a contagem de linhas. Sem métrica explícita, Knowledge.interpret conta clientes.
    ("count", ("conta", "contagem", "count")),
]


def infer_operation(question: str, default: str = "sum") -> str:
    """Infer the aggregation from whole words in the question (accents ignored)."""
    normalized = normalize_text(question)
    for operation, terms in OPERATION_TERMS:
        if any(contains_term(normalized, term) for term in terms):
            return operation
    return default
