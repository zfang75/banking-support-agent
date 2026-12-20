"""v2 evaluation helpers: a budget/cache guard for the LLM, a resumable runner that records an honest latency
estimate, the v2 results table, exact McNemar, and the error-transfer analysis. `harness.py` is left untouched.

Latency. A run served from the disk cache has a meaningless wall time (the v1 ablation runs show 0.002-0.08 s).
Each cached response keeps the latency of the live call that produced it, so for every query we record
    latency_est_s = (wall time - time actually spent inside llm.chat) + sum of the original LLM latencies
i.e. the local work (classifier, gate, retrieval, graph) measured now, plus the LLM time measured when the call was
made. For a fully live run this equals the wall time. For the v1 runs (all live), latency_est_s = wall_time_s.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from tqdm.auto import tqdm

from .. import config as C
from .harness import behaviour_correct, escalation_confusion

SET_ORDER = ["bitext_core", "bitext_hard", "b77_real_inscope", "b77_unsupported", "out_of_domain", "ambiguous"]


class BudgetExceeded(RuntimeError):
    pass


class CacheMiss(RuntimeError):
    pass


class GuardedLLM:
    """Wraps an LLMClient. Counts new (uncached) spend and stops before it passes `budget_usd`; with
    `cache_only=True` any cache miss raises instead of calling the API. Also times every chat() call."""

    def __init__(self, llm, budget_usd: float = 0.0, cache_only: bool = False):
        self.llm, self.budget, self.cache_only = llm, budget_usd, cache_only
        self.provider, self.model = llm.provider, llm.model
        self.new_spend, self.new_calls, self.chat_seconds = 0.0, 0, 0.0
        if cache_only:
            def _refuse(*a, **k):
                raise CacheMiss("cache miss in cache-only mode (no API call made)")
            llm._call_with_retry = _refuse
        self._max_call_usd = 0.01  # generous upper bound for one call of a small model (checked before calling)

    def chat(self, system, user, max_tokens=None):
        if not self.cache_only and self.new_spend + self._max_call_usd > self.budget:
            raise BudgetExceeded(f"budget ${self.budget:.2f} reached (spent ${self.new_spend:.3f} on {self.new_calls} calls)")
        t0 = time.perf_counter()
        try:
            resp = self.llm.chat(system, user, max_tokens)
        finally:
            self.chat_seconds += time.perf_counter() - t0
        if not resp.cached:
            self.new_spend += resp.cost_usd
            self.new_calls += 1
        return resp


def run_v2(system, df: pd.DataFrame, tag: str, guard: GuardedLLM) -> pd.DataFrame:
    """Resumable runner (one JSONL line per query in outputs/runs/<tag>.jsonl) that adds latency_est_s.
    Budget / cache-miss errors stop the run (they are never written as answers)."""
    path = C.RUNS / f"{tag}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["eval_id"] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()
    todo = df[~df["eval_id"].isin(done)]
    with path.open("a") as f:
        for r in tqdm(todo.itertuples(), total=len(todo), desc=tag):
            chat0, t0 = guard.chat_seconds, time.perf_counter()
            out = system.answer(r.query)
            wall, chat = time.perf_counter() - t0, guard.chat_seconds - chat0
            out["latency_est_s"] = round(max(0.0, wall - chat) + out.get("llm_latency_s", 0.0), 3)
            out.update(eval_id=r.eval_id, eval_set=r.eval_set, query=r.query, run_tag=tag)
            f.write(json.dumps(out, default=str) + "\n")
    return load(tag)


def load(tag: str) -> pd.DataFrame:
    run = pd.read_json(C.RUNS / f"{tag}.jsonl", lines=True)
    if "latency_est_s" not in run:  # v1 runs were live: wall time is the real latency
        run["latency_est_s"] = run["wall_time_s"]
    return run


# ------------------------------------------------------------------ metrics
def with_ok(run: pd.DataFrame, eval_df: pd.DataFrame) -> pd.DataFrame:
    d = run.merge(eval_df[["eval_id", "expected_action"]], on="eval_id", how="inner", validate="one_to_one")
    d["ok"] = [behaviour_correct(a, e) for a, e in zip(d["action"], d["expected_action"])]
    return d


def summary_row(run: pd.DataFrame, eval_df: pd.DataFrame, system: str) -> dict:
    """One row: overall + per-set behaviour accuracy, escalation P/R/F1, calls, latency, cost."""
    d = with_ok(run, eval_df)
    esc = escalation_confusion(run, eval_df).iloc[0]
    row = {"system": system, "n": len(d), "behaviour_accuracy": round(d["ok"].mean(), 4),
           "escalation_precision": esc["precision"], "escalation_recall": esc["recall"], "escalation_f1": esc["f1"]}
    for s in SET_ORDER:
        row[s] = round(d.loc[d["eval_set"] == s, "ok"].mean(), 4)
    row.update(mean_llm_calls=round(d["n_llm_calls"].mean(), 3),
               median_latency_s=round(d["latency_est_s"].median(), 3),
               total_cost_usd=round(d["cost_usd"].sum(), 4))
    return row


def mcnemar_exact(ok_a: pd.Series, ok_b: pd.Series) -> dict:
    """Exact (binomial) McNemar on paired correctness. a_only = a right & b wrong."""
    a, b = np.asarray(ok_a, bool), np.asarray(ok_b, bool)
    a_only, b_only = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return {"a_only_right": a_only, "b_only_right": b_only, "mcnemar_exact_p": float(p)}


def paired(base: pd.DataFrame, new: pd.DataFrame, eval_df: pd.DataFrame) -> pd.DataFrame:
    a, b = with_ok(base, eval_df), with_ok(new, eval_df)
    cols = ["eval_id", "action", "ok"]
    b_cols = cols + (["escalation_reason"] if "escalation_reason" in b else [])
    p = a[cols].merge(b[b_cols], on="eval_id", suffixes=("_base", "_new"), validate="one_to_one")
    return eval_df[["eval_id", "eval_set", "query", "expected_action"]].merge(p, on="eval_id")


def error_transfer(base: pd.DataFrame, new: pd.DataFrame, eval_df: pd.DataFrame) -> pd.DataFrame:
    """Every query whose correctness changed: 'fixed' (base wrong -> new right) or 'broken' (base right -> new wrong)."""
    p = paired(base, new, eval_df)
    p = p[p["ok_base"] != p["ok_new"]].copy()
    p.insert(0, "change", np.where(p["ok_new"], "fixed", "broken"))
    return p.sort_values(["change", "eval_set", "eval_id"]).reset_index(drop=True)
