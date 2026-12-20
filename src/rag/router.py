"""v2 phase 2: confidence routing. Cheap path for confident, answerable requests; the full agent for the rest.

The decision is made BEFORE any LLM call, from two local models that already exist:
  conf = top-1 probability of the Task-1 intent classifier (BERT tool, the agent's retrieval filter)
  p    = escalation-gate probability that the knowledge base cannot answer (phase 1)
  light path  if conf >= conf_threshold and p <= gate_max      (a clear, recognisable, answerable request)
  full path   otherwise                                         (the phase-1 agent with the escalation gate)

Light paths: Naive RAG (1 LLM call), or the agent without grading and validation (analyse + generate, 2 calls).
Because the router is deterministic and runs first, a routed system's answer to a query is exactly the answer of
the path it picks; scripts/v2_routing.py uses that to sweep thresholds from the per-path run files, and one
working point is re-run end-to-end through this class to confirm.
"""
from __future__ import annotations

import time
from typing import Callable


class MemoTool:
    """Remembers the last (query -> output) so the full agent does not run the intent classifier a second time."""

    def __init__(self, fn: Callable[[str], tuple[str, float]]):
        self.fn, self._q, self._out = fn, None, None

    def __call__(self, query: str):
        if query != self._q:
            self._q, self._out = query, self.fn(query)
        return self._out


class ConfidenceRouter:
    def __init__(self, light, full, intent_tool: Callable[[str], tuple[str, float]], gate: Callable[[str], float],
                 conf_threshold: float, gate_max: float, name: str = "v2_routed"):
        self.light, self.full, self.intent_tool, self.gate = light, full, intent_tool, gate
        self.conf_threshold, self.gate_max, self.name = conf_threshold, gate_max, name

    def route(self, query: str) -> tuple[str, float, float]:
        _, conf = self.intent_tool(query)
        p = float(self.gate(query))
        path = "light" if (conf >= self.conf_threshold and p <= self.gate_max) else "full"
        return path, float(conf), p

    def answer(self, query: str) -> dict:
        t0 = time.perf_counter()
        path, conf, p = self.route(query)
        router_s = time.perf_counter() - t0
        out = (self.light if path == "light" else self.full).answer(query)
        out["trace"] = [{"step": "router", "output": [path, round(conf, 4), round(p, 4)]}] + list(out.get("trace", []))
        out.update(route=path, route_intent_conf=conf, route_gate_p=p, router_s=round(router_s, 4),
                   routed_system=out.get("system"), system=self.name,
                   router_config={"conf_threshold": self.conf_threshold, "gate_max": self.gate_max},
                   wall_time_s=round(time.perf_counter() - t0, 3))
        return out
