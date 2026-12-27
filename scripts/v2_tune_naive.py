"""v2 phase 3: tune the Naive RAG prompt the way the agent's prompts were tuned, for a fair baseline.

Same procedure as the agent (prompts/CHANGELOG.md, "v2 tuning record"): the same 48-query dev set
(data/processed/dev_queries.parquet, never the eval set), a few iterations reading the failures, then freeze.
Same generator, policy_v1, knowledge base, dense retriever and k=3 as the v1 Naive RAG; only the prompt changes.

    set -a; source .env; set +a
    python scripts/v2_tune_naive.py --prompt naive_rag_v2a          # dev run + summary + failures
    python scripts/v2_tune_naive.py --prompt naive_rag_v2 --eval    # frozen prompt on the eval set (LIVE, capped)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src import config as C
from src.eval.v2 import GuardedLLM, load, run_v2, summary_row, with_ok
from src.rag.systems import NaiveRAG
from src.v2_systems import build_v2_systems, make_llm

COLS = ["behaviour_accuracy", "escalation_f1", "bitext_core", "bitext_hard", "b77_real_inscope", "b77_unsupported",
        "out_of_domain", "ambiguous", "total_cost_usd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--budget", type=float, default=1.0)
    a = ap.parse_args()

    guard = GuardedLLM(make_llm(), budget_usd=a.budget)
    dense = build_v2_systems(guard)["naive"].retriever
    system = NaiveRAG(guard, dense, k=C.RAG_TOP_K, prompt=a.prompt)
    system.name = a.prompt

    if not a.eval:
        dev = pd.read_parquet(C.PROCESSED / "dev_queries.parquet")
        tag = f"dev/{a.prompt}"
        run = run_v2(system, dev, tag, guard)
        rows = [summary_row(load("dev/naive_rag"), dev, "naive_rag@v1"), summary_row(run, dev, a.prompt)]
        print(pd.DataFrame(rows).set_index("system")[COLS].T.to_string())
        d = with_ok(run, dev)
        for _, x in d[~d["ok"]].iterrows():
            print(f"\n[{x.eval_set}] expected={x.expected_action} got={x.action} | {x.query}\n"
                  f"   contexts={x.context_intents}\n   A: {str(x.answer)[:200]}")
    else:
        ev = pd.read_parquet(C.EVAL_SETS_FILE)
        run = run_v2(system, ev, "v2_naive_rag_tuned", guard)
        print(pd.DataFrame([summary_row(load("naive_rag"), ev, "naive_rag@v1"),
                            summary_row(run, ev, a.prompt)]).set_index("system")[COLS].T.to_string())
    print(f"\n{guard.new_calls} new API calls, ${guard.new_spend:.4f} new spend")


if __name__ == "__main__":
    main()
