"""Serving layer and API (offline: a fake agent, no LLM, no models).   python -m pytest tests -q"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.serving import HANDOVER_MSG, SessionMemory, SupportService, mask_pii  # noqa: E402


class FakeAgent:
    """Returns the scripted actions in order and records what text it was asked to answer."""

    def __init__(self, actions):
        self.actions, self.seen = list(actions), []

    def answer(self, query):
        self.seen.append(query)
        a = self.actions.pop(0)
        return {"action": a, "answer": f"[{a}]", "predicted_intent": "block_card", "n_llm_calls": 3,
                "cost_usd": 0.001, "trace": [{"step": "analyze", "output": "x"}], "prompt_version": "v2",
                "escalation_reason": "no supporting evidence" if a == "escalate" else None}


def test_mask_pii_removes_card_email_phone():
    text, found = mask_pii("card 4111 1111 1111 1111, mail me at a.b@example.com or call +1 312 555 0199")
    assert "4111" not in text and "example.com" not in text and "555" not in text
    assert set(found) == {"[CARD NUMBER]", "[EMAIL]", "[PHONE]"}
    assert mask_pii("withdrew 30 pounds, got 10")[1] == []      # amounts the customer writes are kept


def test_clarify_follow_up_is_joined_to_the_original_question():
    agent = FakeAgent(["clarify", "answer"])
    svc = SupportService(agent)
    assert svc.turn("s1", "i forgot it")["action"] == "clarify"
    svc.turn("s1", "my online banking password")
    assert agent.seen[1].startswith("i forgot it") and "my online banking password" in agent.seen[1]
    svc_other = SupportService(FakeAgent(["answer"]))           # memory is per session
    svc_other.turn("s2", "hello")


def test_after_escalation_no_more_llm_calls_and_a_ticket():
    agent = FakeAgent(["escalate"])
    svc = SupportService(agent)
    first = svc.turn("s1", "my card 4111111111111111 was charged twice")
    assert first["handed_over"] and "ticket" in first and "4111" not in str(first["ticket"])
    second = svc.turn("s1", "hello?")
    assert second["answer"] == HANDOVER_MSG and second["n_llm_calls"] == 0 and len(agent.seen) == 1
    m = svc.metrics()
    assert m["turns"] == 2 and m["action_mix"]["escalate"] == 1.0 and m["no_evidence_rate"] == 0.5


def test_memory_keeps_last_turns_and_expires():
    mem = SessionMemory(max_turns=3, ttl_s=0.0)
    s = mem.get("a")
    for i in range(5):
        mem.add(s, "customer", str(i))
    assert [t["text"] for t in s.turns] == ["2", "3", "4"]
    assert mem.get("a").turns == []                            # expired (ttl 0) -> fresh session


def test_api_endpoints():
    pytest.importorskip("fastapi"); pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from app.api import create_app
    client = TestClient(create_app(SupportService(FakeAgent(["answer"]), model="fake/fake")))
    assert client.get("/health").json() == {"status": "ok"}
    r = client.post("/chat", json={"session_id": "s1", "message": "how do I block my card?"}).json()
    assert r["action"] == "answer" and r["intent"] == "block_card"
    assert client.post("/chat", json={"session_id": "", "message": "x"}).status_code == 422
    assert client.get("/metrics").json()["turns"] == 1
    assert client.get("/version").json()["model"] == "fake/fake"
