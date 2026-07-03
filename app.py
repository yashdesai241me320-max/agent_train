"""
Streamlit UI for the Engineering Calculation Agent.

Run:
    export LLM_PROVIDER=groq
    export GROQ_API_KEY=gsk_...
    streamlit run app.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
from agent import run_agent, get_client, PROVIDER

st.set_page_config(page_title="Engineering Calculation Agent", page_icon="⚙️", layout="centered")

st.title("⚙️ Engineering Calculation Agent")
st.caption(
    "Ask engineering questions involving FOS, unit conversion, material properties, or beam "
    "deflection. The agent calls real calculation tools instead of guessing numbers."
)
st.caption(f"LLM provider: **{PROVIDER}**")

with st.expander("Available tools"):
    st.markdown("""
- **calculate_fos** — Factor of Safety from load, cross-section area, yield strength
- **convert_units** — convert between engineering units (force, length, pressure...)
- **lookup_material** — yield strength / density / elastic modulus for common materials
- **beam_deflection** — max deflection for cantilever or simply supported beams

Example: *"What's the FOS for a 5kN load on a 100mm² Al 7075-T6 cross-section?"*
""")

key_env = "GROQ_API_KEY" if PROVIDER == "groq" else "ANTHROPIC_API_KEY"
api_key = os.environ.get(key_env)
if not api_key:
    typed_key = st.text_input(f"{key_env}", type="password", help="Not stored, used only for this session")
    if typed_key:
        os.environ[key_env] = typed_key
        api_key = typed_key

if not api_key:
    st.info(f"Enter your {key_env} to start, or set it as an env var before launching.")
    st.stop()


@st.cache_resource
def load_client(_api_key):
    return get_client()


provider, client = load_client(api_key)

if "history" not in st.session_state:
    st.session_state.history = []

for q, a, trace in st.session_state.history:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        for t in trace:
            st.code(f"{t['tool']}({t['input']}) -> {t['output']}", language="python")
        st.write(a)

question = st.chat_input("e.g. What's the FOS for a 5kN load on a 100mm² Al 7075-T6 section?")

if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking and calling tools..."):
            answer, trace = run_agent(question, provider, client)
        for t in trace:
            st.code(f"{t['tool']}({t['input']}) -> {t['output']}", language="python")
        st.write(answer)
    st.session_state.history.append((question, answer, trace))
