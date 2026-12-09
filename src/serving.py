"""Serving layer: the frozen, evaluated agent for live use, plus conversation memory, PII masking and turn logs.

Used by the FastAPI service (app/api.py) and the Streamlit live mode, so both run exactly the configuration that
was evaluated (prompts v2, BERT intent tool at confidence >= 0.99, hybrid retrieval, grading, validation).

Memory policy (the evaluation itself is single-turn; this is the production behaviour we propose):
  - Short-term memory per session, in process (Redis in production): the last MAX_TURNS turns, expired after
    TTL_S seconds of inactivity. Nothing is written to long-term storage except the masked turn log.
  - Clarify loop: if the agent's last action was "clarify", the customer's next message is combined with the
    original question, so the agent answers the clarified request instead of a fragment ("my card").
  - Hand-over: once a session is escalated, later messages are not sent to the LLM; the customer is told a
    colleague will continue, and the ticket carries the masked transcript and the agent's trace.
  - Masking: card numbers, IBANs, e-mail addresses and phone numbers are replaced before any LLM call and before
    logging, so no such data reaches the model or the logs.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import config as C

FROZEN_PROMPTS = "v2"            # prompts/CHANGELOG.md: agent prompts frozen at v2 before the evaluation run
FROZEN_THRESHOLD = 0.99          # outputs/tables/intent_tool_threshold_sweep.csv (chosen on dev data)
MAX_TURNS, TTL_S, MAX_SESSIONS = 10, 30 * 60, 10_000
HANDOVER_MSG = ("Thanks, a colleague from our support team will continue this conversation with you here. "
                "You don't need to repeat anything: they can see what you have told us.")


# ---------------------------------------------------------------- building the evaluated system
def load_intent_tool():
    """Task-1 classifier as a tool: fine-tuned BERT if present, else TF-IDF + LR, else None (LLM intent)."""
    if (C.OUTPUTS / "bert_intent").exists():
        from .classify.bert import BertIntent
        return BertIntent(C.OUTPUTS / "bert_intent").as_tool(), "bert"
    if (C.OUTPUTS / "tfidf_lr.joblib").exists():
        import joblib
        from .classify.tfidf_lr import as_tool
        return as_tool(joblib.load(C.OUTPUTS / "tfidf_lr.joblib")), "tfidf_lr"
    return None, "none (LLM intent)"


def build_systems(llm=None, splits=None):
    """(intent_tool, naive_rag, agentic_rag, tool_name) with the frozen evaluation configuration."""
    import pandas as pd
    from .llm.client import LLMClient
    from .rag.agentic_rag import AgenticConfig, AgenticRAG
    from .rag.retriever import BM25Retriever, DenseRetriever, build_kb
    from .rag.systems import NaiveRAG
    splits = splits if splits is not None else pd.read_parquet(C.SPLITS_FILE)
    kb = build_kb(splits)
    dense, bm25 = DenseRetriever(kb), BM25Retriever(kb)
    tool, tool_name = load_intent_tool()
    llm = llm or LLMClient()
    agent = AgenticRAG(llm, dense, bm25, classifier=tool, cfg=AgenticConfig(intent_conf_threshold=FROZEN_THRESHOLD),
                       prompt_version=FROZEN_PROMPTS, name="agentic_full")
    return tool, NaiveRAG(llm, dense), agent, tool_name


# ---------------------------------------------------------------- masking
_PII = [
    (re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,3})?\b"), "[IBAN]"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[CARD NUMBER]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL]"),
    (re.compile(r"(?<!\w)\+?\d[\d ()-]{7,}\d\b"), "[PHONE]"),
]


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Replace card numbers, IBANs, e-mails and phone numbers; return the masked text and what was masked."""
    found = []
    for pat, tag in _PII:
        if pat.search(text):
            found.append(tag)
            text = pat.sub(tag, text)
    return text, found


# ---------------------------------------------------------------- conversation memory
@dataclass
class Session:
    turns: list[dict] = field(default_factory=list)   # {"role", "text", "action"?}, masked
    pending_clarification: str | None = None           # original question while a clarifying question is open
    handed_over: bool = False
    last_seen: float = field(default_factory=time.time)


class SessionMemory:
    """Short-term, per-session memory with TTL and LRU eviction (thread-safe; swap for Redis in production)."""

    def __init__(self, max_turns: int = MAX_TURNS, ttl_s: float = TTL_S, max_sessions: int = MAX_SESSIONS):
        self.max_turns, self.ttl_s, self.max_sessions = max_turns, ttl_s, max_sessions
        self._s: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, sid: str) -> Session:
        now = time.time()
        with self._lock:
            for k in [k for k, s in self._s.items() if now - s.last_seen > self.ttl_s]:
                del self._s[k]
            s = self._s.pop(sid, None) or Session()
            s.last_seen = now
            self._s[sid] = s
            while len(self._s) > self.max_sessions:
                self._s.popitem(last=False)
            return s

    def add(self, s: Session, role: str, text: str, action: str | None = None) -> None:
        s.turns.append({"role": role, "text": text, **({"action": action} if action else {})})
        del s.turns[:-self.max_turns]

    def __len__(self) -> int:
        return len(self._s)


def compose_query(s: Session, message: str) -> str:
    """The text the agent sees: a follow-up to an open clarifying question is joined to the original question."""
    if s.pending_clarification:
        return f"{s.pending_clarification}\n(Customer's answer to our clarifying question: {message})"
    return message


# ---------------------------------------------------------------- the conversation service
class SupportService:
    """One customer turn = mask -> memory -> agent -> memory -> masked log. Framework-free (tested without HTTP)."""

    def __init__(self, agent, memory: SessionMemory | None = None, log_path: Path | None = None,
                 intent_tool_name: str = "", model: str = ""):
        self.agent, self.memory = agent, memory or SessionMemory()
        self.log_path = log_path
        self.intent_tool_name, self.model = intent_tool_name, model
        self.stats: Counter = Counter()
        self.latency: list[float] = []

    def turn(self, session_id: str, message: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        s = self.memory.get(session_id)
        masked, found = mask_pii(message)
        self.memory.add(s, "customer", masked)
        if s.handed_over:                                   # already with a human: no LLM call
            out = {"action": "escalate", "answer": HANDOVER_MSG, "n_llm_calls": 0, "cost_usd": 0.0,
                   "predicted_intent": None, "escalation_reason": "session already handed over", "trace": []}
        else:
            query = compose_query(s, masked)
            out = self.agent.answer(query)
            s.pending_clarification = query if out["action"] == "clarify" and not s.pending_clarification else None
            if out["action"] == "escalate":
                s.handed_over = True
        self.memory.add(s, "assistant", out["answer"], out["action"])
        res = {"session_id": session_id, "action": out["action"], "answer": out["answer"],
               "intent": out.get("predicted_intent"), "escalation_reason": out.get("escalation_reason"),
               "masked": found, "n_llm_calls": out.get("n_llm_calls", 0), "cost_usd": out.get("cost_usd", 0.0),
               "latency_s": round(time.perf_counter() - t0, 3), "prompt_version": out.get("prompt_version", ""),
               "handed_over": s.handed_over}
        if s.handed_over and out.get("trace"):
            res["ticket"] = {"transcript": list(s.turns), "trace": out["trace"], "reason": out.get("escalation_reason")}
        self._record(session_id, res, out)
        return res

    def _record(self, sid: str, res: dict, out: dict) -> None:
        reason = (res.get("escalation_reason") or "").lower()
        self.stats.update({"turns": 1, f"action_{res['action']}": 1,
                           "no_evidence": int("no supporting evidence" in reason),
                           "validator_escalation": int("validat" in reason), "masked_turns": int(bool(res["masked"]))})
        self.stats["cost_usd_x1e6"] += int(round(res["cost_usd"] * 1e6))
        self.latency.append(res["latency_s"])
        if self.log_path:                                   # masked, no raw text: action, intent, reason, cost, latency
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "session": hashlib.sha256(sid.encode()).hexdigest()[:12],
                   **{k: res[k] for k in ("action", "intent", "escalation_reason", "n_llm_calls", "cost_usd",
                                          "latency_s", "prompt_version", "masked")}}
            with open(self.log_path, "a") as f:
                f.write(json.dumps(row) + "\n")

    def metrics(self) -> dict[str, Any]:
        """What the maintenance plan monitors: action mix, no-evidence and validator rates, latency, cost."""
        n = max(self.stats["turns"], 1)
        lat = sorted(self.latency) or [0.0]
        return {"turns": self.stats["turns"], "active_sessions": len(self.memory),
                "action_mix": {a: round(self.stats[f"action_{a}"] / n, 3) for a in ("answer", "clarify", "escalate")},
                "no_evidence_rate": round(self.stats["no_evidence"] / n, 3),
                "validator_escalation_rate": round(self.stats["validator_escalation"] / n, 3),
                "masked_turn_rate": round(self.stats["masked_turns"] / n, 3),
                "p50_latency_s": lat[len(lat) // 2], "p95_latency_s": lat[min(len(lat) - 1, int(len(lat) * 0.95))],
                "total_cost_usd": round(self.stats["cost_usd_x1e6"] / 1e6, 6)}
