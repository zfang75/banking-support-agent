"""Build data/processed/dev_v2_queries.parquet: the larger DEV set for v2 (gate check, routing thresholds).

Same columns and set names as eval_sets.parquet. Nothing comes from the BANKING77 test split, the Bitext test split
or the eval set:
  - all 48 queries of the original dev set (dev_queries.parquet);
  - BANKING77-train rows from the gate's HELD-OUT fold (never used to train the gate): 50 mapped, 50 unsupported;
  - Bitext VAL rows not already in the dev set: 30 random (core-like) and 20 with a hard flag.
The 8 out-of-domain and 8 ambiguous queries are the original dev ones (no new hand-written queries).

    python scripts/v2_train_gate.py && python scripts/v2_make_dev.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

from src import config as C
from src.data.eval_sets import HARD_FLAGS, load_b77_mapping
from src.utils import parse_flags

N_B77, N_CORE, N_HARD = 50, 30, 20


def main():
    dev = pd.read_parquet(C.PROCESSED / "dev_queries.parquet")
    gate = pd.read_parquet(C.PROCESSED / "v2_gate_data.parquet")
    splits = pd.read_parquet(C.SPLITS_FILE)
    ho = gate[(gate["gate_split"] == "holdout") & (gate["source"] == "b77_train")]
    mapping = load_b77_mapping().set_index("b77_intent")["bitext_intent"]

    rows = []
    ins = ho[ho["y"] == 0].sample(N_B77, random_state=C.SEED)
    rows += [("b77_real_inscope", r.text, mapping[r.b77_intent], "answer", None, None, r.b77_id) for r in ins.itertuples()]
    uns = ho[ho["y"] == 1].sample(N_B77, random_state=C.SEED)
    rows += [("b77_unsupported", r.text, None, "escalate", None, None, r.b77_id) for r in uns.itertuples()]

    val = splits[(splits["split"] == "val") & ~splits["row_id"].isin(dev["source_id"])]
    core = val.sample(N_CORE, random_state=C.SEED)
    rows += [("bitext_core", r.instruction, r.intent, "answer", r.response, r.flags, r.row_id) for r in core.itertuples()]
    is_hard = val["flags"].map(lambda f: bool(parse_flags(f) & set(HARD_FLAGS)))
    hard = val[is_hard & ~val["row_id"].isin(core["row_id"])].sample(N_HARD, random_state=C.SEED)
    rows += [("bitext_hard", r.instruction, r.intent, "answer", r.response, r.flags, r.row_id) for r in hard.itertuples()]

    new = pd.DataFrame(rows, columns=["eval_set", "query", "gold_intent", "expected_action",
                                      "reference_response", "flags", "source_id"])
    new.insert(0, "eval_id", [f"dv2_{i:03d}" for i in range(len(new))])
    out = pd.concat([dev, new], ignore_index=True)
    ev = pd.read_parquet(C.EVAL_SETS_FILE)
    assert not set(out["query"].str.lower()) & set(ev["query"].str.lower()), "dev_v2 overlaps the eval set"
    assert out["eval_id"].is_unique
    path = C.PROCESSED / "dev_v2_queries.parquet"
    out.to_parquet(path, index=False)
    print(f"wrote {len(out)} queries -> {path}")
    print(out["eval_set"].value_counts().to_string())


if __name__ == "__main__":
    main()
