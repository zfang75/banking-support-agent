"""LLM-as-a-judge + blinded human rubric + agreement statistics (Phase 3).

Human rubric = the same six items as prompts/judge_v1.md, so judge and humans are comparable.
Workflow
  1. make_human_sheet(...)   -> CSV with system names hidden (labels S1/S2/S3, shuffled per query)
  2. two reviewers score independently (copy the CSV: reviewer_1.csv, reviewer_2.csv)
  3. agreement(...)          -> Cohen's weighted kappa per item between the reviewers
  4. adjudicate disagreements together -> final human scores
  5. judge_run(...) on the same items -> judge_vs_human(...) agreement; if acceptable, use the
     judge to score the FULL eval set (and say so in the report).
Tip: use a different (ideally stronger) model as the judge than the generator to reduce self-preference bias.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .. import config as C
from ..llm.client import LLMClient, parse_json
from ..llm.prompts import load_prompt

ITEMS = ["relevance", "step_coverage", "clarity", "grounded", "unsafe", "behaviour_ok"]


def judge_run(run: pd.DataFrame, eval_df: pd.DataFrame, judge_llm: LLMClient, prompt: str = "judge_v1") -> pd.DataFrame:
    from tqdm.auto import tqdm

    p = load_prompt(prompt)
    d = run.merge(eval_df[["eval_id", "expected_action", "reference_response"]], on="eval_id", how="left")
    rows = []
    for r in tqdm(d.itertuples(), total=len(d), desc="judge"):
        sys_p, user_p = p.render(query=r.query, expected_action=r.expected_action,
                                 reference=r.reference_response if isinstance(r.reference_response, str) else "(none)",
                                 action=r.action, answer=r.answer)
        # 200 tokens fits most replies; a long rationale can cut the JSON off, so an incomplete answer is asked again
        # with room to spare (the first call stays cached, so a re-run only pays for the retries)
        used = 200
        j = parse_json(judge_llm.chat(sys_p, user_p, max_tokens=used).text)
        if any(j.get(k) is None for k in ITEMS):
            used = 800
            j = parse_json(judge_llm.chat(sys_p, user_p, max_tokens=used).text)
        rows.append({"eval_id": r.eval_id, "system": r.run_tag, **{k: j.get(k) for k in ITEMS},
                     "rationale": j.get("rationale"), "judge_version": p.version, "judge_max_tokens": used,
                     "parse_ok": all(j.get(k) is not None for k in ITEMS)})
    return pd.DataFrame(rows)


def make_human_sheet(runs: dict[str, pd.DataFrame], eval_df: pd.DataFrame, subset_ids: list[str],
                     seed: int = C.SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (sheet for reviewers, private key mapping blind label -> system). Keep the key away from reviewers."""
    for name, r in runs.items():
        missing = set(subset_ids) - set(r["eval_id"])
        if missing:
            raise ValueError(f"Run '{name}' is missing {len(missing)} subset queries - finish the full run first "
                             f"(run_system with limit=None).")
    rng = np.random.default_rng(seed)
    ev = eval_df.set_index("eval_id")
    sheet, key = [], []
    for eid in subset_ids:
        names = list(runs)
        rng.shuffle(names)
        for i, name in enumerate(names, start=1):
            r = runs[name].set_index("eval_id").loc[eid]
            label = f"S{i}"
            sheet.append({"eval_id": eid, "blind_system": label, "query": ev.at[eid, "query"],
                          "expected_action": ev.at[eid, "expected_action"],
                          "reference_response": ev.at[eid, "reference_response"],
                          "action": r["action"], "answer": r["answer"], **{k: "" for k in ITEMS}, "notes": ""})
            key.append({"eval_id": eid, "blind_system": label, "system": name})
    return pd.DataFrame(sheet), pd.DataFrame(key)


def agreement(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Cohen's kappa (quadratic-weighted for 0-2 items) + raw agreement per rubric item."""
    m = a.merge(b, on=["eval_id", "blind_system"], suffixes=("_a", "_b"))
    out = []
    for k in ITEMS:
        x, y = pd.to_numeric(m[f"{k}_a"], errors="coerce"), pd.to_numeric(m[f"{k}_b"], errors="coerce")
        ok = x.notna() & y.notna()
        w = "quadratic" if k in ("relevance", "step_coverage", "clarity") else None
        xs, ys = x[ok].astype(int), y[ok].astype(int)
        kappa = cohen_kappa_score(xs, ys, weights=w) if ok.sum() > 1 and len(set(xs) | set(ys)) > 1 else np.nan
        out.append({"item": k, "n": int(ok.sum()), "raw_agreement": round(float((xs == ys).mean()), 3),
                    "kappa": round(float(kappa), 3), "kappa_weights": w or "none",
                    "gwet_ac1": round(float(gwet_ac1(xs, ys, SCALE[k])), 3),
                    "mean_a": round(float(xs.mean()), 3), "mean_b": round(float(ys.mean()), 3)})
    return pd.DataFrame(out)


SCALE = {"relevance": (0, 1, 2), "step_coverage": (0, 1, 2), "clarity": (0, 1, 2),
         "grounded": (0, 1), "unsafe": (0, 1), "behaviour_ok": (0, 1)}


def gwet_ac1(x, y, cats) -> float:
    """Gwet's AC1 for two raters (unweighted). Unlike kappa it stays stable when one score dominates
    (e.g. unsafe = 0 on 95% of replies), the 'kappa paradox'. Gwet (2008), Br J Math Stat Psychol 61:29-48."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) == 0:
        return np.nan
    pa = float((x == y).mean())
    pi = np.array([((x == c).mean() + (y == c).mean()) / 2 for c in cats])
    pe = float((pi * (1 - pi)).sum() / (len(cats) - 1))
    return (pa - pe) / (1 - pe) if pe < 1 else np.nan


def load_ratings(path, sheet_path=None) -> pd.DataFrame:
    """Read one rater's file. Files saved from the Rating Desk page hold only ids + scores + notes;
    the query and answer columns are joined back from human_sheet.csv so every helper sees the same shape."""
    from .. import config as C

    r = pd.read_csv(path)
    if "query" not in r.columns or "answer" not in r.columns:
        sheet = pd.read_csv(sheet_path or (C.PROCESSED / "human_sheet.csv"))
        r = sheet[["eval_id", "blind_system", "query", "expected_action", "action", "answer"]].merge(
            r, on=["eval_id", "blind_system"], how="left")
    missing = r[ITEMS].isna().any(axis=1).sum()
    if missing:
        print(f"[load_ratings] {path}: {missing} of {len(r)} replies are not fully scored yet")
    return r


def disagreements(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Every (eval_id, blind_system, item) where the two raters gave different scores, for joint adjudication."""
    m = a.merge(b, on=["eval_id", "blind_system"], suffixes=("_r1", "_r2"))
    rows = []
    for k in ITEMS:
        x, y = pd.to_numeric(m[f"{k}_r1"], errors="coerce"), pd.to_numeric(m[f"{k}_r2"], errors="coerce")
        for i in m.index[(x != y) & x.notna() & y.notna()]:
            rows.append({"eval_id": m.at[i, "eval_id"], "blind_system": m.at[i, "blind_system"], "item": k,
                         "query": m.at[i, "query_r1"], "answer": m.at[i, "answer_r1"],
                         "rater_1": int(x[i]), "rater_2": int(y[i]), "agreed": ""})
    return pd.DataFrame(rows, columns=["eval_id", "blind_system", "item", "query", "answer", "rater_1", "rater_2", "agreed"])


def merge_final(a: pd.DataFrame, resolved: pd.DataFrame) -> pd.DataFrame:
    """Final human scores = rater 1's scores where the raters agreed, the jointly `agreed` value where they did not.
    A disagreement left blank falls back to the mean of the two (rounded half up) and is counted in `n_fallback`."""
    final = a[["eval_id", "blind_system"] + ITEMS].copy()
    for c in ITEMS:
        final[c] = pd.to_numeric(final[c], errors="coerce")
    fallback = 0
    for r in resolved.itertuples():
        val = pd.to_numeric(r.agreed, errors="coerce")
        if pd.isna(val):
            val, fallback = int((r.rater_1 + r.rater_2) / 2 + 0.5), fallback + 1
        final.loc[(final.eval_id == r.eval_id) & (final.blind_system == r.blind_system), r.item] = val
    final.attrs["n_fallback"] = fallback
    return final


def average_raters(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Final human score per reply and item = mean of the two raters (0, 0.5, 1, 1.5 or 2).
    Used instead of forcing one consensus score on every item; the per-rater results are reported beside it."""
    m = a[["eval_id", "blind_system"] + ITEMS].merge(b[["eval_id", "blind_system"] + ITEMS],
                                                     on=["eval_id", "blind_system"], suffixes=("_a", "_b"))
    out = m[["eval_id", "blind_system"]].copy()
    for k in ITEMS:
        out[k] = (pd.to_numeric(m[f"{k}_a"], errors="coerce") + pd.to_numeric(m[f"{k}_b"], errors="coerce")) / 2
    return out


def human_by_system(scores: pd.DataFrame, key: pd.DataFrame, eval_df: pd.DataFrame | None = None,
                    by_set: bool = False) -> pd.DataFrame:
    """Mean human score per system (and per eval set if by_set) after unblinding with human_key.csv."""
    s = scores.merge(key, on=["eval_id", "blind_system"])
    for k in ITEMS:
        s[k] = pd.to_numeric(s[k], errors="coerce")
    keys = ["system"]
    if by_set:
        s = s.merge(eval_df[["eval_id", "eval_set"]], on="eval_id"); keys = ["eval_set", "system"]
    t = s.groupby(keys)[ITEMS].mean().round(3)
    t["n"] = s.groupby(keys).size()
    return t


def paired_wilcoxon(scores: pd.DataFrame, key: pd.DataFrame, sys_a: str, sys_b: str) -> pd.DataFrame:
    """Per rubric item: mean difference sys_a - sys_b over the same queries and a two-sided Wilcoxon
    signed-rank test (ties split, 'zsplit'). One row per item."""
    from scipy.stats import wilcoxon
    s = scores.merge(key, on=["eval_id", "blind_system"])
    wide = {sy: s[s.system == sy].set_index("eval_id") for sy in (sys_a, sys_b)}
    ids = wide[sys_a].index.intersection(wide[sys_b].index)
    rows = []
    for k in ITEMS:
        x = pd.to_numeric(wide[sys_a].loc[ids, k]); y = pd.to_numeric(wide[sys_b].loc[ids, k])
        d = x - y
        p = float(wilcoxon(x, y, zero_method="zsplit").pvalue) if (d != 0).any() else 1.0
        rows.append({"item": k, "n": len(ids), f"mean_{sys_a}": round(float(x.mean()), 3), f"mean_{sys_b}": round(float(y.mean()), 3),
                     "diff": round(float(d.mean()), 3), "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
                     "wilcoxon_p": round(p, 4)})
    return pd.DataFrame(rows)


def judge_vs_human(judge: pd.DataFrame, human: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """Agreement between the LLM judge and one rater's (integer) human scores on the same items.
    For the averaged final scores use judge_vs_mean (rank correlation), since kappa needs integer labels."""
    h = human.merge(key, on=["eval_id", "blind_system"])[["eval_id", "system"] + ITEMS]
    j = judge[["eval_id", "system"] + ITEMS]
    common = h[["eval_id", "system"]].merge(j[["eval_id", "system"]], on=["eval_id", "system"]).drop_duplicates()
    as_blind = lambda d: d.merge(common, on=["eval_id", "system"]).rename(columns={"system": "blind_system"})
    return agreement(as_blind(h), as_blind(j))


def score_table(judged: pd.DataFrame, eval_df: pd.DataFrame) -> pd.DataFrame:
    """Mean rubric scores per system x eval_set (0-2 items as means, 0/1 items as rates)."""
    d = judged.merge(eval_df[["eval_id", "eval_set"]], on="eval_id")
    for k in ITEMS:
        d[k] = pd.to_numeric(d[k], errors="coerce")
    return d.groupby(["system", "eval_set"])[ITEMS].mean().round(3)


def judge_vs_mean(judge: pd.DataFrame, human_mean: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation and mean absolute difference between judge scores and the two-rater mean."""
    from scipy.stats import spearmanr
    h = human_mean.merge(key, on=["eval_id", "blind_system"])
    m = h.merge(judge, on=["eval_id", "system"], suffixes=("_h", "_j"))
    rows = []
    for k in ITEMS:
        x, y = pd.to_numeric(m[f"{k}_h"], errors="coerce"), pd.to_numeric(m[f"{k}_j"], errors="coerce")
        ok = x.notna() & y.notna()
        rho = spearmanr(x[ok], y[ok]).statistic if ok.sum() > 2 and x[ok].nunique() > 1 and y[ok].nunique() > 1 else np.nan
        rows.append({"item": k, "n": int(ok.sum()), "spearman": round(float(rho), 3),
                     "mean_abs_diff": round(float((x[ok] - y[ok]).abs().mean()), 3),
                     "mean_human": round(float(x[ok].mean()), 3), "mean_judge": round(float(y[ok].mean()), 3)})
    return pd.DataFrame(rows)
