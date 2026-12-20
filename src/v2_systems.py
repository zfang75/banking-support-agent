"""Factory for every v2 system, so all v2 scripts build identical configurations.

All of them use the frozen generator (OpenAI gpt-5.4-nano, temperature 0, max_tokens 500, $0.20 / $1.25 per 1M
tokens), the frozen prompts (v2), the same knowledge base and retrievers, and the BERT intent tool at 0.99.
"""
from __future__ import annotations

import os

from . import config as C


def make_llm():
    """The generator of every reported Task-2 result. Needs `set -a; source .env; set +a` first."""
    from openai import OpenAI
    from .llm.client import LLMClient
    assert os.getenv("LLM_MODEL") == "gpt-5.4-nano" and os.getenv("LLM_PROVIDER") == "openai", "source .env first"
    llm = LLMClient(provider="openai", model="gpt-5.4-nano", temperature=0.0, max_tokens=C.LLM_MAX_TOKENS,
                    price_in_per_m=0.20, price_out_per_m=1.25)
    llm._client = OpenAI(timeout=60.0, max_retries=2)  # a stalled request fails fast (the cache key is unchanged)
    return llm


def build_v2_systems(llm) -> dict:
    """{tool, gate, naive, agent_v1, gated, lite}. `llm` is usually a GuardedLLM around make_llm()."""
    from .rag.agentic_rag import AgenticConfig, AgenticRAG
    from .rag.escalation_gate import EscalationGate
    from .rag.router import MemoTool
    from .serving import FROZEN_PROMPTS, FROZEN_THRESHOLD, build_systems
    tool, naive, agent, tool_name = build_systems(llm)
    assert tool_name == "bert", "the frozen agent uses the fine-tuned BERT intent tool (outputs/bert_intent)"
    tool = MemoTool(tool)
    agent.classifier = tool
    gate = EscalationGate.load()
    base = dict(intent_conf_threshold=FROZEN_THRESHOLD)
    gated = AgenticRAG(llm, agent.dense, agent.bm25, classifier=tool, escalation_gate=gate,
                       cfg=AgenticConfig(**base, use_escalation_gate=True), prompt_version=FROZEN_PROMPTS,
                       name="v2_agentic_gate")
    # light agent: analyse -> retrieve -> generate (no grading, no validation; 2 LLM calls)
    lite = AgenticRAG(llm, agent.dense, agent.bm25, classifier=tool,
                      cfg=AgenticConfig(**base, use_grading=False, use_validation=False),
                      prompt_version=FROZEN_PROMPTS, name="v2_agentic_lite")
    return {"tool": tool, "gate": gate, "naive": naive, "agent_v1": agent, "gated": gated, "lite": lite}
