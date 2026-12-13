# BI Agent com Streamlit

Um agente de análise de negócio em Python que usa a base de referência `abt_fiel` (projeto loyalty-predict), responde perguntas em linguagem natural, calcula métricas, agrega dados por dimensões e gera gráficos com Plotly.

> **Sobre a base de dados:** `abt_fiel` é uma **amostra de dados usada para praticar o desenvolvimento de agentes**. Ela não é uma base de produção, e os resultados do agente servem para estudar e testar o projeto, não para tomar decisões de negócio. Veja os [créditos da base](#créditos-da-base-de-dados).

## Recursos

- Base de referência fixa `abt_fiel` em `data/abt_fiel.parquet` 
- Base de conhecimento em `knowledge/`: dicionário de dados, catálogo de métricas derivadas e regras de negócio
- Métricas do catálogo (clientes, taxa de fidelização, pontos líquidos...) ou soma, média, mediana, máximo, mínimo e contagem de qualquer coluna
- Filtros pela pergunta: fase do ciclo de vida ("fiéis", "turistas"), ano ou mês de `dtRef`
- Agrupamentos por ciclo de vida (`descLifeCycleAtual`, `descLifeCycleD28`), mês, ano ou outra dimensão
- A SQL executada aparece em cada resposta, para auditoria
- Gráficos de barras interativos
- DuckDB aberto em modo somente leitura, sem acesso a arquivos externos
- Guardrails contra injeção de prompt e contra números que não vieram do cálculo (veja [Guardrails](#guardrails))
- Modo totalmente local sem chave de API
- Modo opcional com OpenAI: o modelo escolhe métrica, dimensão e filtros via tool calling; o cálculo continua determinístico

## Estrutura

```text
app.py                 Interface Streamlit
src/agent.py           Orquestração do agente
src/knowledge.py       Dicionário, catálogo e interpretação da pergunta → SQL
src/tools.py           Normalização de texto, operações, agregações e gráficos
src/guardrails.py      Detecção de injeção de prompt e checagem dos números da resposta
src/data_store.py      Base DuckDB somente leitura e execução segura de SQL
src/reference_data.py  Carregamento da base de referência (parquet)
scripts/export_abt_fiel.py  Exporta abt_fiel do SQLite para parquet
data/abt_fiel.parquet  Base de referência
knowledge/dicionario.yaml  Dicionário de dados (uma entrada por coluna)
knowledge/metricas.yaml    Métricas derivadas e dimensões
knowledge/regras.md        Regras de negócio (vão para o prompt do LLM)
tests/                 Testes automatizados
```

## Arquitetura

Antes de qualquer modo, `guardrails.detect_injection` verifica a pergunta: tentativas de mudar regras, revelar o prompt ou alterar dados são recusadas sem chamar o LLM.

O agente tem dois modos, e nos dois o cálculo é feito por SQL gerada pelo código e executada no DuckDB:

- **Local (sem chave):** `Knowledge.interpret` procura na pergunta, por palavra inteira e sem acentos, os nomes de colunas e os sinônimos do dicionário e do catálogo. A prioridade é: nome exato de coluna, depois métrica do catálogo, depois sinônimo de coluna, e o termo mais longo vence. Se nenhuma métrica é reconhecida, o agente avisa e lista o catálogo.
- **LLM (com `OPENAI_API_KEY`):** o modelo recebe as regras e o dicionário no prompt e chama as ferramentas `calcular_metrica` (parâmetros limitados ao catálogo) e `consultar_dicionario`. O código valida os argumentos, executa e devolve o resultado, e o modelo redige a resposta. Antes de exibir, `guardrails.unsupported_numbers` confere se cada número do texto veio das ferramentas ou da pergunta; se não, o app mostra o resultado calculado. Se a chamada falhar, o agente volta ao modo local.

```mermaid
flowchart TD
    subgraph OFF["Preparação da base (offline)"]
        DB[("loyalty-predict<br/>data/analytics/database.db<br/>tabela abt_fiel")]
        EXP["scripts/export_abt_fiel.py<br/>conexão SQLite somente leitura<br/>convert_types: numéricas, dtRef→data, texto"]
        PQ[("data/abt_fiel.parquet<br/>5.944 linhas × 96 colunas")]
        DB --> EXP --> PQ
    end

    subgraph LOAD["Carregamento"]
        RD["src/reference_data.py<br/>load_reference_dataframe()"]
        CACHE["app.py · get_data()<br/>@st.cache_data"]
        ERR["st.error + st.stop<br/>parquet ausente"]
        PQ --> RD --> CACHE
        RD -. "FileNotFoundError" .-> ERR
    end

    subgraph UI["Interface Streamlit · app.py"]
        SIDE["Sidebar<br/>linhas, colunas, período dtRef<br/>Limpar conversa"]
        PILLS["st.pills<br/>perguntas de exemplo"]
        CHAT["st.chat_input<br/>pergunta livre"]
        PEND["session_state.pending_question"]
        RENDER["Loop de mensagens<br/>html.escape + plotly_chart(key=chart_i) + dataframe"]
    end

    CACHE --> SIDE
    CACHE -- "df" --> AGENTINIT
    PILLS --> PEND
    CHAT --> PEND
    PEND --> AGENTINIT

    subgraph AGENT["src/agent.py · BusinessAgent.ask(question)"]
        AGENTINIT["BusinessAgent(df, 'abt_fiel', store=get_store(), knowledge)"]
        KN[("knowledge/<br/>dicionario.yaml · metricas.yaml · regras.md")]
        INJ{"guardrails.detect_injection<br/>tentativa de injeção?"}
        REF["Recusa educada<br/>mode = guardrail"]
        MODE{"OPENAI_API_KEY<br/>definida?"}
        INT["Knowledge.interpret<br/>métrica · operação · dimensão · filtros"]
        UNK["Não reconheci a métrica<br/>+ lista do catálogo"]
        LLM["OpenAI tool calling (strict)<br/>calcular_metrica · consultar_dicionario"]
        VAL["spec_from_arguments<br/>valida contra o catálogo"]
        NUM{"guardrails.unsupported_numbers<br/>números com origem?"}
        RUN["BusinessAgent.run<br/>QuerySpec → SQL parametrizada<br/>total + agrupado + gráfico"]
        RES["dict resultado<br/>answer, chart, data, sql, filters,<br/>metric, dimension, operation, mode"]

        KN --> INT
        KN --> LLM
        AGENTINIT --> INJ
        INJ -- sim --> REF --> RES
        INJ -- não --> MODE
        MODE -- não --> INT
        MODE -- sim --> LLM --> VAL --> RUN
        RUN -- "resultado da ferramenta" --> LLM
        LLM -- "texto final" --> NUM
        NUM -- sim --> RES
        NUM -- "não: usa a resposta calculada" --> RES
        LLM -. "falha" .-> INT
        INT -- "métrica encontrada" --> RUN
        INT -- "nenhuma" --> UNK --> RES
        RUN --> RES
        RUN --> RO
    end

    RES --> MSGS["session_state.messages<br/>+ st.rerun()"]
    MSGS --> RENDER

    subgraph SQL["src/data_store.py · DataStore"]
        LDF["open_reference_store()<br/>read_parquet → tabela abt_fiel<br/>@st.cache_resource"]
        LOCK["lock()<br/>copia para arquivo temporário<br/>reabre com read_only=True"]
        MEM[("DuckDB somente leitura<br/>enable_external_access=false<br/>lock_configuration=true")]
        RO{"execute_params<br/>exige SELECT ou WITH<br/>valores como parâmetros"}
        LDF --> LOCK --> MEM
        RO --> MEM
    end

    PQ --> LDF
```

## Guardrails

O usuário do chat não consegue alterar os dados, as regras ou o prompt do modelo:

| Camada | O que faz | Onde |
|---|---|---|
| Banco somente leitura | Depois da carga, o DuckDB é reaberto com `read_only=True`: qualquer `INSERT`, `UPDATE`, `DELETE`, `CREATE` ou `DROP` falha no próprio banco. O acesso a arquivos externos e a configuração ficam bloqueados. | `src/data_store.py` |
| SQL gerada pelo código | O LLM nunca escreve SQL: só escolhe parâmetros limitados ao catálogo (`enum`, `strict: True`), validados em `spec_from_arguments`. | `src/agent.py` |
| Filtro de injeção | Pedidos para ignorar instruções, revelar o prompt, mudar de papel, redefinir métricas ou alterar dados são recusados antes de chamar o LLM. Pedidos de filtro legítimos ("troque a métrica", "exclua os inativos") passam. | `src/guardrails.py` |
| Prompt de sistema | Seção "Segurança": a pergunta não altera regras nem valores, e o modelo não revela suas instruções nem responde fora do escopo da base. | `src/agent.py` |
| Checagem de números | Todo número do texto do LLM precisa ter vindo das ferramentas ou da pergunta (aceita `12.345`/`12,345`, "12,3 mil", percentuais e arredondamento). Se não, o app mostra o resultado calculado com um aviso. | `src/guardrails.py` |
| Interface | Pergunta e resposta são escapadas com `html.escape` antes de ir para o balão do chat. | `app.py` |
| Auditoria | Cada pergunta é registrada no log com o modo, as ferramentas usadas e o guardrail que disparou. | `src/agent.py` |

O filtro de injeção usa padrões fixos e pega as tentativas óbvias. Para frases que escapem dele, quem segura é o prompt reforçado, e a checagem de números impede que um valor inventado apareça na tela.

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

No Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Base de referência

O app lê `data/abt_fiel.parquet`, uma amostra exportada da tabela `abt_fiel` do banco `loyalty-predict/data/analytics/database.db`. A base vem do projeto [loyalty-predict](https://github.com/Sabrina112358/loyalty-predict) (veja os [créditos](#créditos-da-base-de-dados)) e é usada aqui só como material de treino para o desenvolvimento do agente.
Para regenerar o arquivo (por exemplo, após atualizar a ABT):

```bash
python scripts/export_abt_fiel.py [caminho/para/database.db]
```

O caminho também pode ser definido pela variável `ABT_FIEL_DB`. O script converte as colunas (armazenadas como TEXT no SQLite) para numéricas, `dtRef` para data e mantém `idCliente` e `descLifeCycle*` como texto.

## Execução

```bash
streamlit run app.py
```

Abra a URL exibida pelo terminal, normalmente `http://localhost:8501`.

## Integração opcional com OpenAI

O agente funciona sem chave. Com uma chave, o modelo passa a entender perguntas com outras palavras e escolhe a métrica, a dimensão e os filtros por tool calling. Os números continuam vindo da SQL executada pelo código.

```bash
cp .env.example .env
```

Defina `OPENAI_API_KEY` e, opcionalmente, `OPENAI_MODEL` no arquivo `.env`.

## Exemplos de perguntas

- Qual a média de qtdTransacoesVida por descLifeCycleAtual?
- Faça um gráfico de qtdePontosPosVida por descLifeCycleAtual
- Qual a média de flFiel por descLifeCycleD28? (taxa de fiéis)
- Qual o máximo de idadeDias?
- Quantos clientes fiéis em 2025?
- Quantos turistas em março de 2025?
- Pontos líquidos por fase
- Qual a taxa de fidelização por mês?

## Dicionário de dados e regras de negócio

A base de conhecimento fica em `knowledge/` e é editada à mão:

- `dicionario.yaml`: `descricao`, `tipo` (`data`, `id`, `flag`, `numerica`, `categorica`), `unidade`, `janela`, `sinonimos` e, para o ciclo de vida, `valores` com os sinônimos de cada fase. As entradas com `revisar: true` são rascunhos gerados a partir dos nomes das colunas e precisam ser confirmadas.
- `metricas.yaml`: cada métrica tem `nome`, `descricao`, `sinonimos`, `formato` e uma de duas formas de cálculo. Com `sql` (por exemplo `count(DISTINCT "idCliente")`), a agregação é fixa. Com `expressao` + `agregacao`, a pergunta pode trocar a agregação ("média de pontos líquidos"). A seção `dimensoes` define os agrupamentos por `coluna` ou `sql`.
- `regras.md`: regras em texto livre. Vão para o prompt do LLM e aparecem no app em "Dicionário e regras".

Os sinônimos devem ser escritos em minúsculas e sem acento. `tests/test_knowledge.py` verifica se o dicionário cobre todas as colunas da base e se toda métrica do catálogo executa.

## Testes

```bash
pytest -q
```

## Créditos da base de dados

A base `abt_fiel` foi criada em um projeto de estudo desenvolvido por **TeoMeWhy** no projeto original [TeoMeWhy/loyalty-predict](https://github.com/TeoMeWhy/loyalty-predict). Todo o crédito pelos dados pertence ao projeto original.

A versão usada para gerar a amostra deste agente está em [Sabrina112358/loyalty-predict](https://github.com/Sabrina112358/loyalty-predict).