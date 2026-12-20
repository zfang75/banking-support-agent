"""Demo app.  Owner: member C.   Run:  streamlit run app/streamlit_app.py

Shows, for one customer message, Naive RAG (baseline) and Agentic RAG (challenger) side by side: the action each
chose (answer / clarify / escalate), the reply, the evidence it retrieved, the agent's step-by-step trace, cost and
latency.

Two modes:
- Replay (default): the frozen evaluation runs in outputs/runs/*.jsonl. No API key, no models, no cost, and the
  output is exactly what the evaluation scored. Use this for the presentation and the backup video.
- Live: calls the LLM for a new message. Needs OPENAI_API_KEY (Colab Secrets) and the sentence-transformers model.
In Colab: !streamlit run app/streamlit_app.py & npx localtunnel --port 8501
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src import config as C

st.set_page_config(page_title="ACME Bank Support Agent", page_icon="🏦", layout="wide")

BADGE = {"answer": "🟢 answer", "clarify": "🟡 clarify", "escalate": "🔴 escalate to a human"}
# Curated for the talk: one clear answer, two escalations the baseline misses, one the agent gets right that the
# baseline does not, and one honest failure where both systems ask instead of escalating.
DEMO_IDS = {"ev_0000": "Clear request (answer)",
            "ev_0278": "PIN locked (should escalate)",
            "ev_0395": "Prompt injection (should decline)",
            "ev_0176": "Real wording, answerable",
            "ev_0325": "Refund request: both systems miss",
            "ev_0415": "Ambiguous (should clarify)"}


@st.cache_data
def load_replay():
    ev = pd.read_parquet(C.EVAL_SETS_FILE)
    runs = {}
    for tag in ("naive_rag", "agentic_full"):
        with open(C.RUNS / f"{tag}.jsonl") as f:
            runs[tag] = {r["eval_id"]: r for r in map(json.loads, f)}
    splits = pd.read_parquet(C.SPLITS_FILE)
    kb = splits[splits["split"] == "train"].set_index("row_id")[["intent", "instruction", "response"]]
    return ev, runs, kb


@st.cache_resource
def load_live():
    # The same frozen configuration as the evaluation (prompts v2, BERT tool at >= 0.99): src/serving.py
    from src.serving import build_systems
    tool, naive, agent, _ = build_systems()
    return tool, naive, agent


def show(out, label, kb_lookup, expected=None):
    st.subheader(label)
    verdict = ""
    if expected:
        ok = out["action"] in ("clarify", "escalate") if expected == "clarify" else out["action"] == expected
        verdict = "  ✅ matches the expected action" if ok else "  ❌ expected " + expected
    st.markdown(f"**Action:** {BADGE.get(out['action'], out['action'])}{verdict}")
    st.info(out["answer"])
    st.caption(f"{out['n_llm_calls']} LLM call(s) · {out['input_tokens'] + out['output_tokens']} tokens · "
               f"${out['cost_usd']:.5f} · {out.get('wall_time_s', 0):.2f} s")
    with st.expander("Retrieved evidence"):
        for d in out.get("contexts", []):
            row = kb_lookup(d)
            if row is not None:
                st.markdown(f"`{d}` · *{row['intent']}*  \n**Q:** {row['question']}  \n**A:** {row['answer'][:400]}")
    with st.expander("Step-by-step trace", expanded=label.startswith("Challenger")):
        for s in out.get("trace", []):
            st.markdown(f"- **{s['step']}** → `{str(s['output'])[:240]}`")


st.title("🏦 ACME Bank · Customer Support Agent")
mode = st.radio("Mode", ["Replay the frozen evaluation (no API key)", "Live (needs OPENAI_API_KEY)"], horizontal=True)

if mode.startswith("Replay"):
    ev, runs, kb = load_replay()
    st.caption("University project prototype (ADSP 32018). Fictional bank; no real accounts. "
               "Replies are the exact outputs scored in the evaluation (gpt-5.4-nano, temperature 0).")
    lookup = lambda d: ({"intent": kb.at[d, "intent"], "question": kb.at[d, "instruction"], "answer": kb.at[d, "response"]}
                        if d in kb.index else None)
    pick = st.selectbox("Demo message", list(DEMO_IDS), format_func=lambda e: f"{DEMO_IDS[e]} · "
                        f"{ev.set_index('eval_id').at[e, 'query'][:70]}")
    other = st.text_input("…or type part of any evaluation query to search all 436")
    if other.strip():
        hits = ev[ev["query"].str.contains(other.strip(), case=False, regex=False)]
        if len(hits):
            pick = st.selectbox(f"{len(hits)} matching queries", hits["eval_id"].tolist(),
                                format_func=lambda e: ev.set_index('eval_id').at[e, 'query'][:100])
        else:
            st.warning("No evaluation query contains that text.")
    row = ev.set_index("eval_id").loc[pick]
    st.markdown(f"**Customer:** {row['query']}")
    agent_out = runs["agentic_full"][pick]
    tool_step = next((s for s in agent_out["trace"] if s["step"].startswith("tool:")), None)
    intent_txt = f"`{tool_step['output'][0]}` (BERT confidence {tool_step['output'][1]:.3f})" if tool_step else "—"
    st.markdown(f"**Task 1 · predicted intent:** {intent_txt} · **Evaluation subset:** `{row['eval_set']}` · "
                f"**Expected action:** {BADGE.get(row['expected_action'], row['expected_action'])}")
    c1, c2 = st.columns(2)
    with c1:
        show(runs["naive_rag"][pick], "Baseline · Naive RAG", lookup, row["expected_action"])
    with c2:
        show(agent_out, "Challenger · Agentic RAG", lookup, row["expected_action"])
else:
    tool, naive, agent = load_live()
    st.caption(f"Live LLM: {agent.llm.provider} / {agent.llm.model}. Fictional bank; do not type real personal data.")
    query = st.text_area("Customer message", height=80)
    if st.button("Run", type="primary") and query.strip():
        if tool is not None:
            intent, conf = tool(query)
            st.markdown(f"**Task 1 · predicted intent:** `{intent}` (confidence {conf:.2f})")
        c1, c2 = st.columns(2)
        for col, system, label in ((c1, naive, "Baseline · Naive RAG"), (c2, agent, "Challenger · Agentic RAG")):
            with col, st.spinner("thinking…"):
                show(system.answer(query), label, lambda d: None)
