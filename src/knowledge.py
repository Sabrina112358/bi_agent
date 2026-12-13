"""Base de conhecimento do agente: dicionário de dados, catálogo de métricas e regras de negócio.

Os arquivos ficam em ``knowledge/`` e são mantidos à mão:

- ``dicionario.yaml``: descrição, tipo, unidade e sinônimos de cada coluna;
- ``metricas.yaml``: métricas derivadas e dimensões;
- ``regras.md``: regras de negócio em texto (vão para o prompt do LLM).

Este módulo interpreta a pergunta (métrica, operação, dimensão, filtros) e monta a SQL que
o agente executa no DuckDB. Identificadores vêm só desses arquivos; valores de filtro entram
como parâmetros.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .tools import contains_term, infer_operation, normalize_text

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"

AGGREGATIONS = {
    "sum": "sum({})",
    "average": "avg({})",
    "max": "max({})",
    "min": "min({})",
    "count": "count({})",
    "median": "median({})",
}
OPERATION_LABELS = {
    "sum": "total",
    "average": "média",
    "max": "máximo",
    "min": "mínimo",
    "count": "contagem",
    "median": "mediana",
}
FORMATS = {"inteiro", "numero", "percentual"}
NUMERIC_TYPES = {"numerica", "flag"}
LIFECYCLE_COLUMNS = {"atual": "descLifeCycleAtual", "d28": "descLifeCycleD28"}
DEFAULT_DIMENSION = "fase_atual"
MONTHS = {
    "janeiro": 1, "fevereiro": 2, "marco": 3, "abril": 4, "maio": 5, "junho": 6,
    "julho": 7, "agosto": 8, "setembro": 9, "outubro": 10, "novembro": 11, "dezembro": 12,
}
CHART_TERMS = ("grafico", "chart", "plot", "visual", "visualize", "visualizar")


def quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


@dataclass(frozen=True)
class Metric:
    """Uma métrica do catálogo ou uma coluna numérica do dicionário."""

    id: str
    nome: str
    formato: str = "numero"
    descricao: str = ""
    sinonimos: tuple[str, ...] = ()
    sql: str | None = None
    expressao: str | None = None
    agregacao: str = "sum"
    is_column: bool = False

    @property
    def fixed(self) -> bool:
        """Métricas com `sql` têm agregação própria: a operação da pergunta não se aplica."""
        return self.sql is not None

    def aggregate_sql(self, operation: str | None = None) -> str:
        if self.sql is not None:
            return self.sql
        op = operation or self.agregacao
        if op not in AGGREGATIONS:
            raise ValueError(f"Operação inválida: {op}")
        return AGGREGATIONS[op].format(self.expressao)

    def effective_operation(self, operation: str | None) -> str | None:
        if self.fixed:
            return None
        return operation or self.agregacao


@dataclass(frozen=True)
class Dimension:
    id: str
    nome: str
    sql: str
    label: str
    sinonimos: tuple[str, ...] = ()
    ordem: str = "valor"


@dataclass(frozen=True)
class Filter:
    sql: str
    valores: tuple[Any, ...]
    rotulo: str

    def where(self) -> str:
        placeholders = ", ".join("?" for _ in self.valores)
        return f"{self.sql} IN ({placeholders})"


@dataclass
class QuerySpec:
    metric: Metric
    operation: str | None = None
    dimension: Dimension | None = None
    filters: list[Filter] = field(default_factory=list)

    @property
    def value_label(self) -> str:
        return self.metric.id

    def _where(self) -> tuple[str, list[Any]]:
        if not self.filters:
            return "", []
        clause = " WHERE " + " AND ".join(f.where() for f in self.filters)
        params = [v for f in self.filters for v in f.valores]
        return clause, params

    def total_query(self, table: str) -> tuple[str, list[Any]]:
        where, params = self._where()
        expr = self.metric.aggregate_sql(self.operation)
        return f"SELECT {expr} AS {quote(self.value_label)} FROM {quote(table)}{where}", params

    def grouped_query(self, table: str) -> tuple[str, list[Any]]:
        if self.dimension is None:
            raise ValueError("Consulta agrupada sem dimensão.")
        where, params = self._where()
        expr = self.metric.aggregate_sql(self.operation)
        dim = self.dimension
        order = f"{quote(dim.label)} ASC" if dim.ordem == "dimensao" else f"{quote(self.value_label)} DESC NULLS LAST"
        sql = (
            f"SELECT {dim.sql} AS {quote(dim.label)}, {expr} AS {quote(self.value_label)} "
            f"FROM {quote(table)}{where} GROUP BY 1 ORDER BY {order}"
        )
        return sql, params


@dataclass
class Interpretation:
    """O que o modo local entendeu da pergunta."""

    spec: QuerySpec | None
    asks_chart: bool = False
    group: bool = False


def _phrases(*items) -> list[str]:
    return [normalize_text(str(i)).strip() for i in items if str(i).strip()]


def _remove_term(normalized: str, term: str) -> str:
    return normalized.replace(f" {term} ", " ", 1)


class Knowledge:
    def __init__(self, columns: dict, metrics: dict[str, Metric], dimensions: dict[str, Dimension],
                 rules: str, table: str = "abt_fiel"):
        self.columns = columns
        self.metrics = metrics
        self.dimensions = dimensions
        self.rules = rules
        self.table = table

    # ------------------------------------------------------------------ carga
    @classmethod
    def load(cls, directory: str | Path = KNOWLEDGE_DIR) -> "Knowledge":
        directory = Path(directory)
        dictionary = yaml.safe_load((directory / "dicionario.yaml").read_text(encoding="utf-8")) or {}
        catalog = yaml.safe_load((directory / "metricas.yaml").read_text(encoding="utf-8")) or {}
        rules_path = directory / "regras.md"
        rules = rules_path.read_text(encoding="utf-8") if rules_path.exists() else ""

        columns = dictionary.get("colunas", {}) or {}
        metrics = {}
        for metric_id, spec in (catalog.get("metricas") or {}).items():
            metrics[metric_id] = Metric(
                id=metric_id,
                nome=spec.get("nome", metric_id),
                formato=spec.get("formato", "numero"),
                descricao=spec.get("descricao", ""),
                sinonimos=tuple(spec.get("sinonimos") or ()),
                sql=spec.get("sql"),
                expressao=spec.get("expressao"),
                agregacao=spec.get("agregacao", "sum"),
            )
        dimensions = {}
        for dim_id, spec in (catalog.get("dimensoes") or {}).items():
            column = spec.get("coluna")
            dimensions[dim_id] = Dimension(
                id=dim_id,
                nome=spec.get("nome", dim_id),
                sql=quote(column) if column else spec.get("sql", ""),
                label=column or dim_id,
                sinonimos=tuple(spec.get("sinonimos") or ()),
                ordem=spec.get("ordem", "valor"),
            )
        return cls(columns, metrics, dimensions, rules, dictionary.get("tabela", "abt_fiel"))

    def validate(self, data_columns: list[str] | None = None) -> list[str]:
        """Lista problemas de consistência dos arquivos (vazia quando está tudo certo)."""
        problems = []
        if data_columns is not None:
            missing = sorted(set(data_columns) - set(self.columns))
            extra = sorted(set(self.columns) - set(data_columns))
            if missing:
                problems.append(f"Colunas sem entrada no dicionário: {missing}")
            if extra:
                problems.append(f"Colunas no dicionário que não existem na base: {extra}")
        for name, entry in self.columns.items():
            if not (entry or {}).get("descricao"):
                problems.append(f"Coluna {name} sem descrição.")
        for metric in self.metrics.values():
            if (metric.sql is None) == (metric.expressao is None):
                problems.append(f"Métrica {metric.id}: use exatamente um de `sql` ou `expressao`.")
            if metric.agregacao not in AGGREGATIONS:
                problems.append(f"Métrica {metric.id}: agregação inválida {metric.agregacao}.")
            if metric.formato not in FORMATS:
                problems.append(f"Métrica {metric.id}: formato inválido {metric.formato}.")
        for dim in self.dimensions.values():
            if not dim.sql:
                problems.append(f"Dimensão {dim.id}: informe `coluna` ou `sql`.")
        return problems

    # -------------------------------------------------------------- consultas
    def column_type(self, column: str) -> str | None:
        return (self.columns.get(column) or {}).get("tipo")

    def numeric_columns(self, available: list[str]) -> list[str]:
        return [c for c in available if self.column_type(c) in NUMERIC_TYPES]

    def categorical_columns(self, available: list[str]) -> list[str]:
        return [c for c in available if self.column_type(c) == "categorica"]

    def column_metric(self, column: str) -> Metric:
        entry = self.columns.get(column) or {}
        return Metric(
            id=column,
            nome=column,
            formato="numero",
            descricao=entry.get("descricao", ""),
            sinonimos=tuple(entry.get("sinonimos") or ()),
            expressao=quote(column),
            agregacao="sum",
            is_column=True,
        )

    def get_metric(self, name: str, available: list[str]) -> Metric:
        if name in self.metrics:
            return self.metrics[name]
        if name in self.numeric_columns(available):
            return self.column_metric(name)
        raise ValueError(f"Métrica desconhecida: {name}")

    def get_dimension(self, name: str, available: list[str]) -> Dimension:
        if name in self.dimensions:
            return self.dimensions[name]
        for dim in self.dimensions.values():
            if dim.label == name:
                return dim
        if name in self.categorical_columns(available):
            return Dimension(id=name, nome=name, sql=quote(name), label=name)
        raise ValueError(f"Dimensão desconhecida: {name}")

    def lifecycle_values(self) -> dict[str, list[str]]:
        entry = self.columns.get(LIFECYCLE_COLUMNS["atual"]) or {}
        return {value: list(syns or []) for value, syns in (entry.get("valores") or {}).items()}

    def format_value(self, value: Any, metric: Metric, operation: str | None) -> str:
        if value is None or value != value:  # None ou NaN
            return "sem dados"
        fmt = metric.formato
        if metric.is_column:
            entry = self.columns.get(metric.id) or {}
            ratio = entry.get("unidade") == "proporcao" or entry.get("tipo") == "flag"
            fmt = "percentual" if ratio and operation in ("average", "median", "max", "min") else "numero"
            if operation == "count":
                fmt = "inteiro"
        if fmt == "percentual":
            return f"{float(value) * 100:,.1f}%"
        if fmt == "inteiro":
            return f"{float(value):,.0f}"
        return f"{float(value):,.2f}"

    # ---------------------------------------------------------- interpretação
    def _match(self, normalized: str, candidates: list[tuple[str, int, Any]]):
        """Escolhe o candidato presente com maior prioridade e, depois, o termo mais longo."""
        found = [(prio, len(term), term, target) for term, prio, target in candidates
                 if term and f" {term} " in normalized]
        if not found:
            return None, None
        prio, _, term, target = max(found, key=lambda f: (f[0], f[1]))
        return target, term

    def resolve_metric(self, question: str, available: list[str]) -> tuple[Metric | None, str | None]:
        normalized = normalize_text(question)
        candidates: list[tuple[str, int, Any]] = []
        for column in self.numeric_columns(available):
            candidates += [(t, 3, ("col", column)) for t in _phrases(column)]
            syns = (self.columns.get(column) or {}).get("sinonimos") or []
            candidates += [(t, 1, ("col", column)) for t in _phrases(*syns)]
        for metric in self.metrics.values():
            candidates += [(t, 2, ("cat", metric.id)) for t in _phrases(metric.id.replace("_", " "), *metric.sinonimos)]
        target, term = self._match(normalized, candidates)
        if target is None:
            return None, None
        kind, name = target
        return (self.metrics[name] if kind == "cat" else self.column_metric(name)), term

    def resolve_dimension(self, question: str, available: list[str]) -> tuple[Dimension | None, str | None]:
        normalized = normalize_text(question)
        candidates: list[tuple[str, int, Any]] = []
        # Nome exato de coluna categórica vale em qualquer posição; sinônimos só depois de "por".
        for column in self.categorical_columns(available):
            candidates += [(t, 3, column) for t in _phrases(column)]
        for dim in self.dimensions.values():
            for syn in _phrases(*dim.sinonimos):
                for prefix in ("por", "por cada", "por a", "por o"):
                    candidates.append((f"{prefix} {syn}", 2, dim.id))
        target, term = self._match(normalized, candidates)
        if target is None:
            return None, None
        return self.get_dimension(target, available), term

    def resolve_filters(self, question: str) -> list[Filter]:
        normalized = normalize_text(question)
        filters: list[Filter] = []

        use_d28 = contains_term(normalized, "d28") or contains_term(normalized, "28 dias atras")
        lifecycle_column = LIFECYCLE_COLUMNS["d28" if use_d28 else "atual"]
        phases = [value for value, syns in self.lifecycle_values().items()
                  if any(contains_term(normalized, s) for s in syns)]
        if phases:
            filters.append(Filter(quote(lifecycle_column), tuple(phases), f"{lifecycle_column} = {', '.join(phases)}"))

        month = None
        named = re.search(r" (" + "|".join(MONTHS) + r") (?:de )?(20\d{2}) ", normalized)
        numeric = re.search(r" (0?[1-9]|1[0-2]) (20\d{2}) ", normalized) or None
        iso = re.search(r" (20\d{2}) (0[1-9]|1[0-2]) ", normalized)
        if named:
            month = f"{named.group(2)}-{MONTHS[named.group(1)]:02d}"
        elif numeric:
            month = f"{numeric.group(2)}-{int(numeric.group(1)):02d}"
        elif iso:
            month = f"{iso.group(1)}-{iso.group(2)}"
        if month:
            filters.append(Filter("strftime(\"dtRef\", '%Y-%m')", (month,), f"mês = {month}"))
        else:
            years = sorted({int(y) for y in re.findall(r" (20\d{2})(?= )", normalized)})
            if years:
                filters.append(Filter('year("dtRef")', tuple(years), f"ano = {', '.join(map(str, years))}"))
        return filters

    def interpret(self, question: str, available: list[str]) -> Interpretation:
        normalized = normalize_text(question)
        asks_chart = any(contains_term(normalized, t) for t in CHART_TERMS)
        metric, metric_term = self.resolve_metric(question, available)
        if metric is None and "clientes" in self.metrics and any(
            contains_term(normalized, t) for t in ("quantos", "quantas")
        ):
            # "Quantos turistas em 2025?": sem métrica explícita, "quantos" conta clientes.
            metric, metric_term = self.metrics["clientes"], ""
        if metric is None:
            return Interpretation(spec=None, asks_chart=asks_chart)

        # Os termos já usados pela métrica e pela dimensão não podem virar filtro
        # ("taxa de fiéis" não filtra a fase Fiel).
        rest = _remove_term(normalized, metric_term) if metric_term else normalized
        dimension, dim_term = self.resolve_dimension(rest, available)
        if dim_term:
            rest = _remove_term(rest, dim_term)
        filters = self.resolve_filters(rest)

        wants_group = dimension is not None or asks_chart or contains_term(normalized, "por") or contains_term(normalized, "top")
        if wants_group and dimension is None and DEFAULT_DIMENSION in self.dimensions:
            dimension = self.dimensions[DEFAULT_DIMENSION]

        operation = metric.effective_operation(infer_operation(question, default=metric.agregacao))
        spec = QuerySpec(metric=metric, operation=operation, dimension=dimension, filters=filters)
        return Interpretation(spec=spec, asks_chart=asks_chart, group=dimension is not None)

    # ----------------------------------------------------------- uso pelo LLM
    def search(self, term: str, limit: int = 10) -> list[dict]:
        needle = normalize_text(term).strip()
        if not needle:
            return []
        hits = []
        for metric in self.metrics.values():
            text = normalize_text(" ".join([metric.id, metric.nome, metric.descricao, *metric.sinonimos]))
            if needle in text:
                hits.append({"tipo": "metrica", "id": metric.id, "nome": metric.nome, "descricao": metric.descricao})
        for name, entry in self.columns.items():
            entry = entry or {}
            text = normalize_text(" ".join([name, entry.get("descricao", ""), *(entry.get("sinonimos") or [])]))
            if needle in text:
                hits.append({"tipo": "coluna", "id": name, **{k: v for k, v in entry.items() if k != "valores"}})
        return hits[:limit]

    def prompt_context(self, available: list[str]) -> str:
        lines = ["## Métricas do catálogo (use o id)"]
        for m in self.metrics.values():
            agg = "agregação fixa" if m.fixed else f"agregação padrão {m.agregacao}"
            lines.append(f"- {m.id}: {m.nome} — {m.descricao} ({agg})")
        lines.append("\n## Dimensões (use o id)")
        for d in self.dimensions.values():
            lines.append(f"- {d.id}: {d.nome}")
        lines.append("\n## Colunas da base")
        for name in available:
            entry = self.columns.get(name) or {}
            lines.append(f"- {name} [{entry.get('tipo', '?')}]: {entry.get('descricao', '')}")
        lines.append("\n## Fases do ciclo de vida")
        lines.append(", ".join(self.lifecycle_values()))
        return "\n".join(lines)
