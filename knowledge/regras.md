# Regras de negócio da base abt_fiel

Este arquivo é lido pelo agente: o texto vai para o prompt do LLM (quando há chave de API)
e aparece no app em "Dicionário e regras". Escreva regras curtas e objetivas.

## Origem e amostragem

- A base vem de `target.sql` do projeto loyalty-predict e é uma **amostra para modelagem**, não o total de clientes:
  - exclui os registros em que o cliente estava em `05-Perdido` no `dtRef`;
  - sorteia **até 2 snapshots por cliente** (`random()`), e só mantém snapshots com dados de ciclo de vida.
- Por isso, contagens ("quantos clientes", "quantos fiéis") referem-se à amostra. Diga isso na resposta
  quando a pergunta parecer pedir o total real de clientes.

## Granularidade e snapshots

- Cada linha é um **snapshot** de um cliente em uma data de referência (`dtRef`).
  O mesmo cliente aparece em várias datas: a base tem ~5,9 mil linhas e ~3,2 mil clientes.
- **Sem filtro na pergunta, o agente usa todas as linhas e todos os clientes.**
- Quando a pergunta pede um filtro (período, fase do ciclo de vida ou valor de coluna),
  o agente aplica a seleção antes de calcular.
- Para contar clientes use a métrica `clientes` (`count(DISTINCT idCliente)`), nunca a contagem de linhas.
- Somas de colunas `*Vida` em várias datas somam o mesmo cliente mais de uma vez;
  para análise por cliente, prefira filtrar uma safra (`dtRef`) ou usar médias.

## Período

- `dtRef` é **diário** de 2024-03-01 a 2025-08-01, mais duas datas mensais: 2025-09-01 e 2025-10-01.
- "em 2025" filtra o ano de `dtRef`; "em março de 2025" ou "03/2025" filtra o mês.

## Ciclo de vida

- `descLifeCycleAtual`: fase no `dtRef`. `descLifeCycleD28`: fase 28 dias antes (vazia para quem não existia).
- Fases (`life_cycle.sql`), pela ordem de avaliação, em dias desde a última transação ("última")
  e intervalo entre a penúltima e a última ("intervalo"):
  - `01-Curioso`: primeira transação há até 7 dias;
  - `02-Fiel`: última há até 7 dias e intervalo de até 14 dias;
  - `03-Turista`: última entre 8 e 14 dias;
  - `04-Desencantado`: última entre 15 e 28 dias;
  - `05-Perdido`: última há mais de 28 dias;
  - `02-Reconquistado`: última há até 7 dias e intervalo de 15 a 27 dias;
  - `02-Recuperado`: última há até 7 dias e intervalo acima de 27 dias.
- `05-Perdido` **nunca aparece em `descLifeCycleAtual`** (excluído da amostra); só existe em `descLifeCycleD28`.
- "Fiéis", "turistas", "curiosos" etc. na pergunta filtram a fase no `dtRef`, a menos que a pergunta fale em D28.

## Fidelidade (`flFiel`)

- `flFiel` é a **variável resposta do modelo**: vale 1 quando o cliente está em `02-Fiel` **28 dias depois** do `dtRef`.
- Não confunda com a fase no `dtRef`: "clientes fiéis" filtra `descLifeCycleAtual = 02-Fiel`;
  "vão ficar fiéis", "taxa de fidelização" ou "target" usam `flFiel`.

## Janelas e unidades

- Sufixos `Vida`, `D7`, `D14`, `D28`, `D56`: toda a vida ou últimos N dias até `dtRef`.
- Colunas `pct*` são proporções entre 0 e 1 (exiba como percentual).
- `qtdePontosPos*` são pontos ganhos (positivos); `qtdePontosNeg*` são pontos gastos e **já vêm negativos**.
  Saldo = `Pos + Neg`.
- Colunas da plataforma de cursos (`qtdCursos*`, colunas de curso como `python2025`, `qtdDiasUltiAtividade`)
  estão vazias para ~96% da base (clientes sem conta na plataforma); médias usam só quem tem valor.
- Manhã, tarde e noite usam a hora UTC registrada: 10h–14h, 15h–21h e 22h–9h.

## Limites

- O agente só calcula métricas do catálogo (`metricas.yaml`) ou agregações de colunas do dicionário.
- Não invente valores: toda resposta numérica vem de uma consulta executada.
