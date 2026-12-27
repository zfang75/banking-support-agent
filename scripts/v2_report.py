"""v2 tables from the run files (no LLM calls). Old tables in outputs/tables/ are never overwritten.

    python scripts/v2_report.py

Writes
  outputs/tables/v2_results.csv          eval set: overall + per-set accuracy, escalation P/R/F1, calls, latency, cost
  outputs/tables/v2_mcnemar.csv          exact McNemar of every v2 system vs the v1 agent (agentic_full)
  outputs/tables/v2_error_transfer.csv   every eval query whose correctness changed vs the v1 agent
  outputs/tables/v2_dev_results.csv      the same summary on dev_v2 (what the decisions were based on)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src import config as C
from src.eval.v2 import error_transfer, load, mcnemar_exact, summary_row, with_ok

V1 = {"direct_llm": "Direct LLM (v1)", "naive_rag": "Naive RAG (v1)", "agentic_full": "Agentic RAG (v1)"}
V2 = {"v2_agentic_gate": "Agentic RAG + escalation gate (phase 1)",
      "v2_routed": "Confidence-routed: gate + light agent (phase 2, working point chosen on dev)",
      "v2_naive_rag_tuned": "Naive RAG, prompt tuned on the dev set (phase 3, fair baseline)"}
EXTRA = [("agentic_full", "v2_naive_rag_tuned"), ("v2_agentic_gate", "v2_naive_rag_tuned"),
         ("v2_routed", "v2_naive_rag_tuned"), ("v2_naive_rag_tuned", "naive_rag")]  # (a, b): a_only vs b_only


def exists(tag):
    return (C.RUNS / f"{tag}.jsonl").exists()


def main():
    ev = pd.read_parquet(C.EVAL_SETS_FILE)
    tags = [t for t in {**V1, **V2} if exists(t)]
    res = pd.DataFrame([summary_row(load(t), ev, t) for t in tags])
    res.insert(1, "label", res["system"].map({**V1, **V2}))
    for t in tags:
        assert res.loc[res["system"] == t, "n"].iloc[0] == len(ev), f"{t} does not cover the whole eval set"
    res.to_csv(C.TABLES / "v2_results.csv", index=False)
    print(res.T.to_string(header=False))

    base = with_ok(load("agentic_full"), ev).set_index("eval_id")
    mc, transfers = [], []
    for t in [t for t in V2 if exists(t)]:
        new = with_ok(load(t), ev).set_index("eval_id").loc[base.index]
        mc.append({"comparison": f"{t} vs agentic_full", **mcnemar_exact(new["ok"], base["ok"])})
        transfers.append(error_transfer(load("agentic_full"), load(t), ev).assign(system=t))
    for x, y in EXTRA:
        if exists(x) and exists(y):
            A = with_ok(load(x), ev).set_index("eval_id"); B = with_ok(load(y), ev).set_index("eval_id").loc[A.index]
            r = mcnemar_exact(A["ok"], B["ok"])
            mc.append({"comparison": f"{x} vs {y}", "a_only_right": r["a_only_right"], "b_only_right": r["b_only_right"],
                       "mcnemar_exact_p": r["mcnemar_exact_p"]})
    if mc:
        mc = pd.DataFrame(mc).rename(columns={"a_only_right": "first_only_right", "b_only_right": "second_only_right"})
        mc.to_csv(C.TABLES / "v2_mcnemar.csv", index=False)
        print("\n" + mc.to_string(index=False))
        tr = pd.concat(transfers)
        tr.to_csv(C.TABLES / "v2_error_transfer.csv", index=False)
        print("\n" + tr.groupby(["system", "change", "eval_set"]).size().to_string())

    dev = pd.read_parquet(C.PROCESSED / "dev_v2_queries.parquet")
    dtags = [t for t in ("dev/v2_agentic_full", "dev/v2_agentic_gate", "dev/v2_naive_rag", "dev/v2_agentic_lite") if exists(t)]
    if dtags:
        dres = pd.DataFrame([summary_row(load(t), dev, t) for t in dtags])
        dres.to_csv(C.TABLES / "v2_dev_results.csv", index=False)
        print("\nDEV\n" + dres.T.to_string(header=False))


if __name__ == "__main__":
    main()
