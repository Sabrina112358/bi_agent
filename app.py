import html
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.agent import BusinessAgent
from src.data_store import DataStore
from src.reference_data import TABLE_NAME, load_reference_dataframe, open_reference_store

load_dotenv()

st.set_page_config(page_title="AI Office - Agente de Negócios", page_icon="📊", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px;}
[data-testid="stMetric"] {background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 14px; padding: 16px;}
.chat-bubble {border-radius: 14px; padding: 14px 16px; background: #f1f5f9; margin-bottom: 8px;}
.answer-bubble {border-radius: 14px; padding: 16px; background: #eef2ff; border-left: 4px solid #6366f1;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def get_data() -> pd.DataFrame:
    return load_reference_dataframe()


@st.cache_resource
def get_store() -> DataStore:
    return open_reference_store()


try:
    base_df = get_data()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "table_name" not in st.session_state:
    st.session_state.table_name = TABLE_NAME
if "last_question" not in st.session_state:
    st.session_state.last_question = ""
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

with st.sidebar:
    st.title("📊 AI Office - Agente de Negócios")
    st.caption("Pergunte, calcule e visualize")

    if st.button("Limpar conversa", width="stretch"):
        st.session_state.messages = []
        st.session_state.last_question = ""
        st.session_state.pending_question = None

    st.divider()
    st.subheader("Fonte de dados")
    st.write("**Base:** Customer Lifetime Value (CLTV) (loyalty-predict)")
    st.write(f"**Linhas:** {len(base_df):,}")
    st.write(f"**Colunas:** {len(base_df.columns)}")
    if "dtRef" in base_df.columns:
        st.write(f"**Período (dtRef):** {base_df['dtRef'].min():%d/%m/%Y} a {base_df['dtRef'].max():%d/%m/%Y}")

st.title("Analista de negócios com IA")
st.caption("Use linguagem natural para calcular métricas e criar visualizações.")

df = base_df
numeric_columns = df.select_dtypes(include="number").columns.tolist()
categorical_columns = df.select_dtypes(exclude="number").columns.tolist()

cols = st.columns(3)
with cols[0]:
    st.metric("Linhas", f"{len(df):,}")
with cols[1]:
    st.metric("Colunas", len(df.columns))
with cols[2]:
    st.metric("Métricas numéricas", len(numeric_columns))

sample_questions = [
    "Qual a média de qtdTransacoesVida por descLifeCycleAtual?",
    "Faça um gráfico de qtdePontosPosVida por descLifeCycleAtual",
    "Qual a média de flFiel por descLifeCycleD28?",
    "Qual o máximo de idadeDias?",
]

selected = st.pills(
    "Experimente",
    sample_questions,
    selection_mode="single",
    key="sample_question",
)

with st.expander("Prévia dos dados", expanded=False):
    st.dataframe(df.head(20), width="stretch", hide_index=True)

# with st.expander("Consulta SQL segura", expanded=False):
#     sql = st.text_area("Consulta SELECT", value=f'Select * from "{st.session_state.table_name}" limit 20')
#     if st.button("Executar consulta"):
#         try:
#             result = get_store().execute_readonly(sql)
#             st.dataframe(result, width="stretch", hide_index=True)
#         except Exception as exc:
#             st.error(str(exc))
# st.divider()

for index, message in enumerate(st.session_state.messages):
    if message["role"] == "user":
        # O texto é escapado: só o <div> do balão é HTML; pergunta e resposta não podem injetar HTML.
        st.markdown(f'<div class="chat-bubble"><strong>Você</strong><br>{html.escape(message["content"])}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="answer-bubble"><strong>BI Agent</strong><br>{html.escape(message["content"])}</div>', unsafe_allow_html=True)
        if message.get("chart"):
            st.plotly_chart(message["chart"], width="stretch", key=f"chart_{index}")
        if message.get("data") is not None:
            st.dataframe(message["data"], width="stretch", hide_index=True)

chat_question = st.chat_input(
    "Faça uma pergunta sobre os dados...",
    submit_mode="disable",
)

if chat_question:
    st.session_state.pending_question = chat_question
elif selected and selected != st.session_state.last_question:
    st.session_state.pending_question = selected

question = st.session_state.pending_question

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    agent = BusinessAgent(df, st.session_state.table_name, store=get_store())
    with st.spinner("Analisando dados..."):
        result = agent.ask(question)
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "chart": result.get("chart"),
        "data": result.get("data"),
    })
    st.session_state.last_question = question
    st.session_state.pending_question = None
    st.rerun()
