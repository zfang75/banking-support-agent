"""Offline tests for the v2 upgrade (escalation gate). Scripted LLM only: no API calls, no credit used.

    LLM_PROVIDER=mock python -m pytest tests -q
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from test_pipeline import (ANALYZE, ANSWER, BANKING, GENERATE, GRADE, VALIDATE, make_agent,  # noqa: F401
                           standin)

HAPPY = {ANALYZE: BANKING, GRADE: {"relevant": [1, 2]}, GENERATE: ANSWER,
         VALIDATE: {"verdict": "pass", "problems": [], "should_escalate": False}}


class FixedGate:
    """Stand-in gate: returns a fixed probability and counts calls."""
    def __init__(self, p, threshold=0.9):
        self.p, self.threshold, self.calls = p, threshold, 0

    def __call__(self, query):
        self.calls += 1
        return self.p


def _gated_agent(standin, replies, gate, **cfg):
    agent, llm = make_agent(standin, replies, **cfg)
    agent.escalation_gate = gate
    return agent, llm


# ------------------------------------------------------------------ agent wiring
def test_gate_switch_off_is_identical_to_v1(standin):
    """Default config: even with a gate attached and confident, nothing changes (same calls, trace, action)."""
    base, llm0 = make_agent(standin, HAPPY)
    gate = FixedGate(0.99)
    gated, llm1 = _gated_agent(standin, HAPPY, gate)  # use_escalation_gate defaults to False
    a, b = base.answer("block my card"), gated.answer("block my card")
    assert gate.calls == 0 and llm0.calls == llm1.calls
    assert [s["step"] for s in a["trace"]] == [s["step"] for s in b["trace"]]
    assert (a["action"], a["answer"], a["contexts"], a["n_llm_calls"]) == (b["action"], b["answer"], b["contexts"], b["n_llm_calls"])
    assert b["escalation_gate_p"] is None


def test_confident_gate_escalates_right_after_analyze(standin):
    gate = FixedGate(0.97, threshold=0.9)
    agent, llm = _gated_agent(standin, {ANALYZE: {**BANKING, "needs_clarification": True}}, gate, use_escalation_gate=True)
    out = agent.answer("can I hold euros in my account?")
    assert out["action"] == "escalate" and llm.calls == [ANALYZE] and out["n_llm_calls"] == 1
    assert out["retrieval_rounds"] == 0 and out["contexts"] == []
    assert "escalation gate" in out["escalation_reason"] and out["escalation_gate_p"] == pytest.approx(0.97)
    assert any(s["step"] == "tool:escalation_gate" for s in out["trace"])


def test_unconfident_gate_keeps_the_v1_path(standin):
    base, llm0 = make_agent(standin, HAPPY)
    agent, llm1 = _gated_agent(standin, HAPPY, FixedGate(0.40, threshold=0.9), use_escalation_gate=True)
    a, b = base.answer("block my card"), agent.answer("block my card")
    assert llm0.calls == llm1.calls and a["action"] == b["action"] == "answer"
    assert b["escalation_gate_p"] == pytest.approx(0.40)


def test_config_threshold_overrides_gate_threshold(standin):
    agent, _ = _gated_agent(standin, HAPPY, FixedGate(0.80, threshold=0.9), use_escalation_gate=True,
                            escalation_gate_threshold=0.75)
    assert agent.answer("block my card")["action"] == "escalate"


def test_gate_not_consulted_for_out_of_scope(standin):
    gate = FixedGate(0.99)
    agent, llm = _gated_agent(standin, {ANALYZE: {**BANKING, "is_banking": False}}, gate, use_escalation_gate=True)
    out = agent.answer("what's the weather")
    assert out["action"] == "escalate" and gate.calls == 0 and llm.calls == [ANALYZE]


# ------------------------------------------------------------------ gate data, threshold, model
def _fake_b77():
    """Three intents: one answerable (mapped), one UNSUPPORTED, one low-confidence (must be dropped)."""
    rows = []
    for intent, stem in (("activate_my_card", "activate card"), ("exchange_rate", "exchange rate"), ("change_pin", "change pin")):
        for i in range(30):
            rows.append((f"{intent}_{i}", f"{stem} question number {i} about {['x', 'y', 'z'][i % 3]}{i * 7}", intent, "train"))
    rows.append(("t0", "how do I activate my new card", "activate_my_card", "test"))
    return pd.DataFrame(rows, columns=["b77_id", "text", "b77_intent", "b77_split"])


def test_gate_data_labels_leakage_and_groups():
    from src.rag.escalation_gate import build_gate_data
    b77 = _fake_b77()
    leaked = b77.loc[b77["b77_id"] == "exchange_rate_3", "text"].iloc[0]
    data, extra = build_gate_data(b77, eval_queries=[leaked], dev_queries=["unrelated dev text"])
    rep = extra["report"]
    assert set(data["b77_intent"]) == {"activate_my_card", "exchange_rate"}            # low-confidence intent dropped
    assert rep["dropped_low_confidence_intent"] == 30
    assert dict(zip(data["b77_intent"], data["y"])) == {"activate_my_card": 0, "exchange_rate": 1}
    assert leaked not in set(data["text"]) and rep["eval_near_duplicates_dropped"] >= 1  # near-dup of eval removed
    assert rep["eval_exact_duplicates"] == 1
    assert (data.groupby("group_id")["gate_split"].nunique() == 1).all()                 # groups never cross
    assert set(data["gate_split"]) == {"train", "holdout"} and "test" not in set(b77.loc[b77["b77_id"].isin(data["b77_id"]), "b77_split"])


def test_recall_at_fpr_picks_lowest_feasible_threshold():
    from src.rag.escalation_gate import recall_at_fpr
    pos = np.array([0.95, 0.90, 0.80, 0.60])
    neg = {"a": np.array([0.10, 0.20, 0.85]), "b": np.array([0.10] * 10)}
    r = recall_at_fpr(pos, neg, max_fpr=0.0, min_threshold=0.5)
    assert r["threshold"] == pytest.approx(0.90) and r["recall"] == pytest.approx(0.5)
    r = recall_at_fpr(pos, neg, max_fpr=0.34, min_threshold=0.5)  # one of three negatives may fire
    assert r["threshold"] == pytest.approx(0.5) and r["recall"] == 1.0


def test_tfidf_gate_fit_save_load_roundtrip(tmp_path):
    from src.rag.escalation_gate import EscalationGate
    texts = ["activate my card", "activate new card please", "what is the exchange rate", "exchange rate for euros"] * 5
    y = [0, 0, 1, 1] * 5
    g = EscalationGate(kind="tfidf_lr", reg=3.0, threshold=0.6).fit(texts, y)
    assert g("exchange rate today") > 0.5 > g("activate card")
    g.save(tmp_path / "gate.joblib")
    g2 = EscalationGate.load(tmp_path / "gate.joblib")
    assert g2.threshold == 0.6 and g2("exchange rate today") == pytest.approx(g("exchange rate today"))


# ------------------------------------------------------------------ v2 evaluation helpers
def test_mcnemar_exact_matches_binomial():
    from src.eval.v2 import mcnemar_exact
    a = [True] * 14 + [False] * 17 + [True] * 50
    b = [False] * 14 + [True] * 17 + [True] * 50
    r = mcnemar_exact(a, b)
    assert (r["a_only_right"], r["b_only_right"]) == (14, 17)
    assert r["mcnemar_exact_p"] == pytest.approx(0.7201, abs=1e-4)  # same value as task2_mcnemar.csv
    assert mcnemar_exact([True, False], [True, False])["mcnemar_exact_p"] == 1.0


def test_guarded_llm_cache_only_and_budget(tmp_path, monkeypatch):
    from src import config as C
    from src.eval.v2 import BudgetExceeded, CacheMiss, GuardedLLM
    from src.llm.client import LLMClient
    monkeypatch.setattr(C, "LLM_CACHE", tmp_path)
    warm = LLMClient(provider="mock")
    warm.chat("sys", "cached question")                       # put one reply in the (temporary) cache
    g = GuardedLLM(LLMClient(provider="mock"), cache_only=True)
    assert g.chat("sys", "cached question").cached and g.new_calls == 0
    with pytest.raises(CacheMiss):
        g.chat("sys", "never seen")
    g2 = GuardedLLM(LLMClient(provider="mock"), budget_usd=0.0)
    with pytest.raises(BudgetExceeded):
        g2.chat("sys", "another new question")


def test_error_transfer_lists_fixed_and_broken():
    from src.eval.v2 import error_transfer
    ev = pd.DataFrame({"eval_id": ["e1", "e2", "e3"], "eval_set": ["b77_unsupported", "b77_real_inscope", "ambiguous"],
                       "query": ["q1", "q2", "q3"], "expected_action": ["escalate", "answer", "clarify"]})
    base = pd.DataFrame({"eval_id": ["e1", "e2", "e3"], "action": ["clarify", "answer", "clarify"]})
    new = pd.DataFrame({"eval_id": ["e1", "e2", "e3"], "action": ["escalate", "escalate", "escalate"],
                        "escalation_reason": ["gate", "gate", "gate"]})
    t = error_transfer(base, new, ev)
    assert dict(zip(t["eval_id"], t["change"])) == {"e1": "fixed", "e2": "broken"}  # e3: clarify->escalate both OK


# ------------------------------------------------------------------ phase 2: confidence router
class _FakeSystem:
    def __init__(self, name):
        self.name, self.queries = name, []

    def answer(self, query):
        self.queries.append(query)
        return {"system": self.name, "action": "answer", "answer": self.name, "n_llm_calls": 1, "trace": [{"step": "x"}]}


def _router(conf, p, conf_t=0.99, gate_max=0.3):
    from src.rag.router import ConfidenceRouter
    light, full = _FakeSystem("light"), _FakeSystem("full")
    return ConfidenceRouter(light, full, lambda q: ("block_card", conf), lambda q: p, conf_t, gate_max), light, full


@pytest.mark.parametrize("conf,p,expected", [(0.999, 0.1, "light"), (0.98, 0.1, "full"), (0.999, 0.5, "full"),
                                             (0.99, 0.3, "light")])  # thresholds are inclusive
def test_router_picks_light_only_when_confident_and_answerable(conf, p, expected):
    r, light, full = _router(conf, p)
    out = r.answer("q")
    assert out["route"] == expected and out["routed_system"] == expected and out["system"] == "v2_routed"
    assert (light.queries, full.queries) == ((["q"], []) if expected == "light" else ([], ["q"]))
    assert out["trace"][0]["step"] == "router" and out["trace"][1]["step"] == "x"


def test_memo_tool_runs_classifier_once_per_query():
    from src.rag.router import MemoTool
    calls = []
    tool = MemoTool(lambda q: calls.append(q) or ("x", 0.9))
    tool("a"); tool("a"); tool("b"); tool("a")
    assert calls == ["a", "b", "a"]


def test_router_full_path_reuses_agent_with_gate(standin):
    """Routed to the full path, the answer is exactly the gated agent's answer (same LLM calls)."""
    from src.rag.router import ConfidenceRouter
    gated, llm = _gated_agent(standin, HAPPY, FixedGate(0.2, threshold=0.9), use_escalation_gate=True)
    ref, llm_ref = _gated_agent(standin, HAPPY, FixedGate(0.2, threshold=0.9), use_escalation_gate=True)
    r = ConfidenceRouter(_FakeSystem("light"), gated, lambda q: ("block_card", 0.5), gated.escalation_gate, 0.99, 0.3)
    out, want = r.answer("block my card"), ref.answer("block my card")
    assert out["route"] == "full" and llm.calls == llm_ref.calls and out["action"] == want["action"]
