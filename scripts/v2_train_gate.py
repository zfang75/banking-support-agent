"""v2 phase 1: build the escalation-gate data, compare three gates, pick one and its threshold on DEV data only.

    python scripts/v2_train_gate.py            # writes outputs/escalation_gate.joblib + outputs/tables/v2_gate_*.csv

Selection data (never the eval set):
  positives  = held-out BANKING77-train rows of UNSUPPORTED intents      (want: escalate)
  negatives  = held-out BANKING77-train rows of mapped intents           (want: no escalation)
             + every Bitext VAL query (synthetic wording the gate never saw)
Training data: the BANKING77-train fold, plus (decided 2026-12-20, after the BANKING77-only gates hit the
false-escalation cap on Bitext wording) 150 Bitext TRAIN queries per intent as extra "answerable" rows, with
near-duplicates of the eval set, the dev set and Bitext val removed. Both variants are kept in the selection table.
Rule: per model, the lowest threshold >= 0.5 whose false-escalation rate is <= 1% on BOTH negative groups; then the
model with the highest held-out recall wins (among the b77+bitext variants), ties (within 1 point) go to the faster
model. No LLM calls.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import config as C
from src.data.load import load_banking77
from src.rag.escalation_gate import (GATE_FILE, KINDS, EscalationGate, bitext_negatives, build_gate_data,
                                     recall_at_fpr)
from src.utils import set_seed

MAX_FPR, MIN_T, C_GRID, BITEXT_PER_INTENT = 0.01, 0.5, (0.3, 1.0, 3.0), 150


def main():
    set_seed(C.SEED)
    b77 = load_banking77()
    ev = pd.read_parquet(C.EVAL_SETS_FILE)          # used ONLY to remove near-duplicates from the training data
    dev = pd.read_parquet(C.PROCESSED / "dev_queries.parquet")
    splits = pd.read_parquet(C.SPLITS_FILE)
    bitext_val = splits.loc[splits["split"] == "val", "instruction"].tolist()

    data, extra = build_gate_data(b77, ev["query"].tolist(), dev["query"].tolist())
    bx_neg, bx_rep = bitext_negatives(splits, ev["query"].tolist() + dev["query"].tolist() + bitext_val,
                                      per_intent=BITEXT_PER_INTENT)
    rep = {**extra["report"], **bx_rep}
    print(json.dumps(rep, indent=2))
    pd.DataFrame([rep]).to_csv(C.TABLES / "v2_gate_leakage.csv", index=False)
    extra["dropped"][["b77_id", "text", "b77_intent", "y", "max_sim_eval", "max_sim_dev"]] \
        .sort_values("max_sim_eval", ascending=False).to_csv(C.TABLES / "v2_gate_dropped_near_duplicates.csv", index=False)
    data = pd.concat([data.drop(columns=["max_sim_eval", "max_sim_dev"]).assign(source="b77_train"), bx_neg],
                     ignore_index=True)
    data.to_parquet(C.PROCESSED / "v2_gate_data.parquet", index=False)

    ho = data[data["gate_split"] == "holdout"]
    variants = {"b77_only": data[(data["gate_split"] == "train") & (data["source"] == "b77_train")],
                "b77+bitext": data[data["gate_split"] == "train"]}
    lat_q = ho.sample(200, random_state=C.SEED)["text"].tolist()
    rows, gates = [], {}
    for kind in KINDS:
        for vname, tr in variants.items():
            g0 = EscalationGate(kind=kind)
            X_tr = g0.features(tr["text"].tolist(), fit=True)
            X_ho, X_bx = g0.features(ho["text"].tolist()), g0.features(bitext_val)
            for c in C_GRID:
                g = EscalationGate(kind=kind, reg=c, tfidf=g0.tfidf).fit(None, tr["y"], X=X_tr)
                p_ho, p_bx = g.predict_proba(None, X=X_ho), g.predict_proba(None, X=X_bx)
                p_pos, p_neg = p_ho[(ho["y"] == 1).values], p_ho[(ho["y"] == 0).values]
                r = recall_at_fpr(p_pos, {"b77_inscope": p_neg, "bitext_val": p_bx}, MAX_FPR, MIN_T)
                g.threshold = r["threshold"]
                rows.append({"train_data": vname, "gate": kind, "C": c, "n_train": len(tr),
                             "auc_holdout": round(roc_auc_score(ho["y"], p_ho), 4), **r,
                             "n_pos": len(p_pos), "n_neg_b77": len(p_neg), "n_bitext_val": len(p_bx)})
                gates[(vname, kind, c)] = g
        ms = gates[("b77+bitext", kind, 1.0)].latency_ms(lat_q)  # latency does not depend on C or training rows
        for r in rows:
            if r["gate"] == kind:
                r["latency_ms_median"] = round(ms, 2)
        print(f"{kind}: latency {ms:.1f} ms")

    tab = pd.DataFrame(rows)
    cand = tab[tab["train_data"] == "b77+bitext"]
    per_kind = cand.loc[cand.groupby("gate")["recall"].idxmax()]
    top = per_kind["recall"].max()
    chosen = per_kind[per_kind["recall"] >= top - 0.01].sort_values("latency_ms_median").iloc[0]
    tab["chosen"] = (tab["train_data"] == "b77+bitext") & (tab["gate"] == chosen["gate"]) & (tab["C"] == chosen["C"])
    tab.round(4).to_csv(C.TABLES / "v2_gate_model_selection.csv", index=False)
    print(tab.round(4).to_string(index=False))

    gate = gates[("b77+bitext", chosen["gate"], chosen["C"])]
    gate.meta = {"selected_on": "BANKING77-train holdout fold + Bitext val", "train_data": "b77+bitext",
                 "max_fpr": MAX_FPR, "min_threshold": MIN_T,
                 "recall_holdout": float(chosen["recall"]), "seed": C.SEED, **rep}
    gate.save(GATE_FILE)
    print(f"\nchosen: {chosen['gate']} C={chosen['C']} threshold={gate.threshold:.4f} -> {GATE_FILE}")

    # information only: how often the gate fires on the 48-query dev set, per set (no LLM involved)
    p = gate.predict_proba(dev["query"].tolist())
    print(dev.assign(fires=p >= gate.threshold).groupby("eval_set")["fires"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
