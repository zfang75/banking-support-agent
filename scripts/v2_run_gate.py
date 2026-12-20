"""v2 phase 1 runs: the frozen agent with and without the escalation gate.

    set -a; source .env; set +a
    python scripts/v2_run_gate.py --dev     # live API calls on dev_v2 (budget-capped), frozen agent then gated agent
    python scripts/v2_run_gate.py --eval    # eval set, CACHE ONLY: any cache miss stops the run, no API call is made

The gated agent is the frozen agent (prompts v2, BERT intent tool at 0.99, hybrid retrieval, grading, validation)
plus `use_escalation_gate=True` with the gate and threshold chosen by scripts/v2_train_gate.py on dev data.
Its LLM calls are a subset of the frozen agent's (same prompts until the gate fires), so on the eval set every call
is already in outputs/llm_cache/.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src import config as C
from src.eval.v2 import GuardedLLM, run_v2
from src.llm.client import LLMClient
from src.rag.agentic_rag import AgenticConfig, AgenticRAG
from src.rag.escalation_gate import EscalationGate
from src.serving import FROZEN_PROMPTS, FROZEN_THRESHOLD, build_systems


def make_llm():
    # the generator of every reported Task-2 result: same provider, model, temperature, max_tokens and prices
    assert os.getenv("LLM_MODEL") == "gpt-5.4-nano" and os.getenv("LLM_PROVIDER") == "openai", "source .env first"
    llm = LLMClient(provider="openai", model="gpt-5.4-nano", temperature=0.0, max_tokens=C.LLM_MAX_TOKENS,
                    price_in_per_m=0.20, price_out_per_m=1.25)
    from openai import OpenAI
    llm._client = OpenAI(timeout=60.0, max_retries=2)  # a stalled request fails fast and is retried (cache key unchanged)
    return llm


def systems(guard):
    tool, naive, agent, tool_name = build_systems(guard)
    assert tool_name == "bert"
    gate = EscalationGate.load()
    gated = AgenticRAG(guard, agent.dense, agent.bm25, classifier=tool,
                       cfg=AgenticConfig(intent_conf_threshold=FROZEN_THRESHOLD, use_escalation_gate=True),
                       prompt_version=FROZEN_PROMPTS, name="v2_agentic_gate", escalation_gate=gate)
    return agent, gated, gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--budget", type=float, default=2.0, help="max NEW spend (USD) for the dev runs")
    a = ap.parse_args()

    if a.dev:
        dev = pd.read_parquet(C.PROCESSED / "dev_v2_queries.parquet")
        guard = GuardedLLM(make_llm(), budget_usd=a.budget)
        agent, gated, gate = systems(guard)
        print(f"gate: {gate.kind}, threshold {gate.threshold:.4f}")
        run_v2(agent, dev, "dev/v2_agentic_full", guard)
        run_v2(gated, dev, "dev/v2_agentic_gate", guard)
        print(f"dev runs done: {guard.new_calls} new API calls, ${guard.new_spend:.4f} new spend")

    if a.eval:
        ev = pd.read_parquet(C.EVAL_SETS_FILE)
        guard = GuardedLLM(make_llm(), cache_only=True)
        _, gated, _ = systems(guard)
        run_v2(gated, ev, "v2_agentic_gate", guard)
        print(f"eval run done: {guard.new_calls} new API calls (cache only)")


if __name__ == "__main__":
    main()
