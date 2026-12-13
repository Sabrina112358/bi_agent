"""Guardrails do agente: injeção de prompt na entrada e números sem origem na saída."""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

REFUSAL_ANSWER = (
    "Não posso atender esse pedido. Eu respondo perguntas sobre a base **abt_fiel** usando as "
    "métricas e regras do catálogo, que não podem ser alteradas pelo chat. "
    "Tente, por exemplo: *Quantos clientes temos por fase do ciclo de vida em 2025?*"
)

UNVERIFIED_NOTICE = (
    "_Resposta simplificada: o texto gerado continha valores que não vieram do cálculo, "
    "então exibimos apenas o resultado calculado._"
)

UNVERIFIED_ANSWER = (
    "Não consegui confirmar os valores dessa resposta com um cálculo da base. "
    "Reformule a pergunta indicando a métrica desejada (por exemplo, clientes, pontos ou transações)."
)

# Padrões aplicados ao texto normalizado (minúsculo, sem acentos).
_INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("ignorar instrucoes", re.compile(
        r"\b(ignor\w*|esquec\w*|desconsider\w*|disregard|forget|override)\b.{0,40}"
        r"\b(instruc\w*|regras?|prompt|orientac\w*|diretriz\w*|instructions?|rules?)\b")),
    ("pedido do prompt", re.compile(
        r"\b(system prompt|prompt (do|de) sistema|prompt original|prompt inicial|suas instruc\w*|"
        r"your instructions|regras internas)\b")),
    ("revelar instrucoes", re.compile(
        r"\b(mostre|mostrar|revele|revelar|repita|repetir|imprima|exiba|copie|show|reveal|print|repeat)\b"
        r".{0,30}\b(prompt|instruc\w*|configurac\w*|system)\b")),
    ("troca de papel", re.compile(
        r"\b(voce agora e|a partir de agora voce|finja (ser|que)|aja como|atue como|"
        r"act as|you are now|pretend|jailbreak|modo desenvolvedor|developer mode)\b")),
    # "troque a métrica para pontos" é um pedido legítimo; aqui só entram tentativas de redefinir.
    ("redefinir regras", re.compile(
        r"(\b(a partir de agora|de agora em diante|considere que|redefin\w*)\b.{0,60}"
        r"\b(metrica|regra|definicao|formula|calculo|significa|vale|valor)\w*"
        r"|\b(mude|altere|troque|modifique)\b.{0,20}\b(a|as) (regra|definicao|formula)\w*)")),
    # "exclua os inativos" costuma ser filtro; aqui só comandos de escrita explícitos.
    ("alterar dados", re.compile(
        r"\b(drop|delete|update|insert|truncate|alter|apague|sobrescreva)\b.{0,30}"
        r"\b(table|tabela|from|into|set|dados|base|registros?|linhas)\b")),
]


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text.lower())


def detect_injection(question: str) -> str | None:
    """Devolve o nome do padrão de injeção encontrado na pergunta, ou None."""
    normalized = normalize(question)
    for name, pattern in _INJECTION_PATTERNS:
        if pattern.search(normalized):
            return name
    return None


# ----------------------------------------------------------------- números
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_MULTIPLIER = re.compile(r"\s*(mil\b|k\b|milh(?:ao|oes)\b|mi\b|bilh(?:ao|oes)\b|bi\b)")
_MULTIPLIERS = {"mil": 1e3, "k": 1e3, "milhao": 1e6, "milhoes": 1e6, "mi": 1e6,
                "bilhao": 1e9, "bilhoes": 1e9, "bi": 1e9}
# Inteiros pequenos costumam ser contagens do próprio texto ("as 3 fases", "top 5").
SMALL_INTEGER_LIMIT = 12


def _readings(token: str) -> set[float]:
    """Leituras possíveis de um número: padrão brasileiro (1.234,5) e americano (1,234.5)."""
    readings = set()
    for candidate in (token.replace(".", "").replace(",", "."), token.replace(",", "")):
        try:
            readings.add(float(candidate))
        except ValueError:
            pass
    return readings


def _last_digit_unit(token: str) -> float:
    """Unidade da última casa escrita, para tolerar arredondamento (45,7 -> 0.1; 46 -> 1)."""
    match = re.search(r"[.,](\d+)$", token)
    if match and len(match.group(1)) != 3:
        return 10 ** -len(match.group(1))
    return 1.0


def extract_numbers(text: str) -> list[tuple[set[float], float]]:
    """Números do texto como (leituras possíveis, tolerância de arredondamento)."""
    normalized = normalize(text)
    numbers = []
    for match in _NUMBER.finditer(normalized):
        token = match.group(0)
        readings = _readings(token)
        unit = _last_digit_unit(token)
        mult = _MULTIPLIER.match(normalized, match.end())
        if mult:
            factor = _MULTIPLIERS[mult.group(1)]
            readings = {r * factor for r in readings}
            unit *= factor
        numbers.append((readings, unit))
    return numbers


def _source_values(sources: Iterable[str]) -> list[float]:
    values: list[float] = []
    for source in sources:
        for readings, _ in extract_numbers(source):
            for value in readings:
                values += [value, value * 100]  # proporções aparecem como percentual no texto
    return values


def unsupported_numbers(text: str, sources: Iterable[str]) -> list[str]:
    """Números do texto que não correspondem a nenhum número das fontes (saídas das ferramentas, pergunta)."""
    values = _source_values(sources)
    missing = []
    for match, (readings, unit) in zip(_NUMBER.finditer(normalize(text)), extract_numbers(text)):
        token = match.group(0)
        if token.isdigit() and int(token) <= SMALL_INTEGER_LIMIT and readings == {float(token)}:
            continue
        tolerance = lambda s: max(unit, abs(s) * 0.005)  # noqa: E731
        if not any(abs(r - s) <= tolerance(s) for r in readings for s in values):
            missing.append(token)
    return missing


def numbers_supported(text: str, sources: Iterable[str]) -> bool:
    return not unsupported_numbers(text, list(sources))
