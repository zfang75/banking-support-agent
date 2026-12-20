"""v2 phase 2: confidence routing. Light path for confident, answerable requests; phase-1 agent for the rest.

    set -a; source .env; set +a
    python scripts/v2_routing.py --features     # router inputs (BERT intent conf, gate p) for dev_v2 and the eval set
    python scripts/v2_routing.py --dev-runs     # LIVE, budget-capped: Naive RAG and the light agent on dev_v2
    python scripts/v2_routing.py --eval-runs    # CACHE ONLY: the light agent on the eval set
    python scripts/v2_routing.py --sweep        # threshold sweep on dev AND eval, working point chosen on dev only
    python scripts/v2_routing.py --confirm      # CACHE ONLY: the chosen router end-to-end on the eval set
    python scripts/v2_routing.py --plot         # outputs/figures/v2_routing_tradeoff.png

Working-point rule (fixed before any eval number was computed): on dev_v2, among all sweep points whose behaviour
accuracy is at most 1 point below the phase-1 agent's dev accuracy, take the lowest total cost; ties -> higher
accuracy, then the more conservative (higher) confidence threshold. The eval sweep is reported, never used to choose.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from src import config as C
from src.eval.harness import behaviour_correct
from src.eval.v2 import GuardedLLM, SET_ORDER, load, run_v2, summary_row, with_ok

FEAT = {"dev": C.RUNS / "dev" / "v2_router_features.parquet", "eval": C.RUNS / "v2_router_features.parquet"}
RUNS = {  # dataset -> path -> run tag
    "dev": {"full": "dev/v2_agentic_gate", "naive": "dev/v2_naive_rag", "lite": "dev/v2_agentic_lite",
            "v1": "dev/v2_agentic_full"},
    "eval": {"full": "v2_agentic_gate", "naive": "naive_rag", "lite": "v2_agentic_lite", "v1": "agentic_full"},
}
CONF_GRID = [0.0, 0.5, 0.9, 0.95, 0.99, 0.995, 0.999, 0.9995, 0.9999, 2.0]   # 2.0 = never take the light path
GATE_GRID = [0.1, 0.3, 0.5, None]                                              # None = the gate's own threshold
MAX_DROP = 0.01
CHOICE_FILE = C.TABLES / "v2_routing_choice.json"


def data(ds):
    return pd.read_parquet(C.PROCESSED / "dev_v2_queries.parquet") if ds == "dev" else pd.read_parquet(C.EVAL_SETS_FILE)


# ------------------------------------------------------------------ features (no LLM)
def features():
    from src.classify.bert import BertIntent
    from src.rag.escalation_gate import EscalationGate
    bert, gate = BertIntent(C.OUTPUTS / "bert_intent"), EscalationGate.load()
    tool = bert.as_tool()
    for ds in ("dev", "eval"):
        df = data(ds)
        q = df["query"].tolist()
        conf = bert.predict_proba(q).max(1)
        f = pd.DataFrame({"eval_id": df["eval_id"], "intent_conf": conf, "gate_p": gate.predict_proba(q)})
        # single-query latency of each router input, the way the router calls them
        sample = q[:100]
        tool(sample[0]); gate(sample[0])
        t_b, t_g = [], []
        for s in sample:
            t0 = time.perf_counter(); tool(s); t_b.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); gate(s); t_g.append(time.perf_counter() - t0)
        f["bert_s"], f["gate_s"] = float(np.median(t_b)), float(np.median(t_g))
        f.to_parquet(FEAT[ds], index=False)
        print(ds, len(f), f[["intent_conf", "gate_p"]].describe().round(3).loc[["mean", "50%"]].to_dict(),
              f"bert {f['bert_s'].iloc[0] * 1000:.1f} ms, gate {f['gate_s'].iloc[0] * 1000:.2f} ms")


# ------------------------------------------------------------------ runs
def runs(ds, budget):
    from src.v2_systems import build_v2_systems, make_llm
    guard = GuardedLLM(make_llm(), budget_usd=budget, cache_only=(ds == "eval"))
    s = build_v2_systems(guard)
    df = data(ds)
    if ds == "dev":
        run_v2(s["naive"], df, RUNS["dev"]["naive"], guard)
    run_v2(s["lite"], df, RUNS[ds]["lite"], guard)
    print(f"{ds} runs done: {guard.new_calls} new API calls, ${guard.new_spend:.4f} new spend")


# ------------------------------------------------------------------ sweep (exact composition of per-path runs)
def compose(ds, light, conf_t, gate_max, gate_thr):
    """Per-query records of the routed system = the record of the path the router picks."""
    df, f = data(ds), pd.read_parquet(FEAT[ds])
    gm = gate_thr if gate_max is None else gate_max
    take_light = (f["intent_conf"] >= conf_t) & (f["gate_p"] <= gm)
    route = pd.Series(np.where(take_light, "light", "full"), index=f["eval_id"])
    full = load(RUNS[ds]["full"]).set_index("eval_id")
    lt = load(RUNS[ds][light]).set_index("eval_id")
    cols = ["action", "n_llm_calls", "cost_usd", "latency_est_s", "input_tokens", "output_tokens"]
    rec = pd.concat([lt.loc[route.index[route == "light"], cols], full.loc[route.index[route == "full"], cols]])
    rec = rec.loc[df["eval_id"]].reset_index()
    ff = f.set_index("eval_id").loc[rec["eval_id"]]
    # router overhead: the gate always; BERT is new work only when the light path is Naive RAG (the agents run it anyway)
    extra = ff["gate_s"].values + np.where((route.loc[rec["eval_id"]].values == "light") & (light == "naive"),
                                           ff["bert_s"].values, 0.0)
    rec["latency_est_s"] = rec["latency_est_s"] + extra
    rec["route"] = route.loc[rec["eval_id"]].values
    return rec.merge(df[["eval_id", "eval_set", "query"]], on="eval_id")


def sweep():
    from src.rag.escalation_gate import EscalationGate
    gate_thr = EscalationGate.load().threshold
    rows = []
    for ds in ("dev", "eval"):
        df = data(ds)
        ref = {k: summary_row(load(RUNS[ds][k]), df, k) for k in ("v1", "full")}
        for light in ("naive", "lite"):
            for gm in GATE_GRID:
                for ct in CONF_GRID:
                    rec = compose(ds, light, ct, gm, gate_thr)
                    r = summary_row(rec, df, "routed")
                    r.update(dataset=ds, light_path=light, conf_threshold=ct,
                             gate_max=round(gate_thr if gm is None else gm, 4),
                             share_light=round((rec["route"] == "light").mean(), 4),
                             cost_vs_v1_agent=round(r["total_cost_usd"] / ref["v1"]["total_cost_usd"] - 1, 4),
                             acc_vs_phase1=round(r["behaviour_accuracy"] - ref["full"]["behaviour_accuracy"], 4))
                    rows.append(r)
    tab = pd.DataFrame(rows).drop(columns=["system"])
    dev = tab[tab["dataset"] == "dev"]
    ok = dev[dev["acc_vs_phase1"] >= -MAX_DROP - 1e-9]
    best = ok.sort_values(["total_cost_usd", "behaviour_accuracy", "conf_threshold"],
                          ascending=[True, False, False]).iloc[0]
    choice = {"light_path": best["light_path"], "conf_threshold": float(best["conf_threshold"]),
              "gate_max": float(best["gate_max"]), "rule": f"dev accuracy >= phase-1 dev accuracy - {MAX_DROP}; min cost",
              "dev": best[["behaviour_accuracy", "total_cost_usd", "share_light", "acc_vs_phase1",
                           "cost_vs_v1_agent"]].to_dict()}
    CHOICE_FILE.write_text(json.dumps(choice, indent=2, default=float))
    key = ["light_path", "conf_threshold", "gate_max"]
    tab["chosen"] = (tab[key] == best[key]).all(axis=1)
    tab = tab[["dataset", "light_path", "conf_threshold", "gate_max", "chosen", "share_light", "behaviour_accuracy",
               "acc_vs_phase1", "escalation_f1", *SET_ORDER, "mean_llm_calls", "median_latency_s", "total_cost_usd",
               "cost_vs_v1_agent", "escalation_precision", "escalation_recall", "n"]]
    tab.to_csv(C.TABLES / "v2_routing_sweep.csv", index=False)
    print(json.dumps(choice, indent=2, default=float))
    show = ["light_path", "conf_threshold", "gate_max", "share_light", "behaviour_accuracy", "acc_vs_phase1",
            "total_cost_usd", "cost_vs_v1_agent", "median_latency_s"]
    for ds in ("dev", "eval"):
        print(f"\n{ds}\n" + tab[tab["dataset"] == ds][show + ["chosen"]].to_string(index=False))


# ------------------------------------------------------------------ end-to-end confirmation of the chosen point
def confirm():
    from src.rag.router import ConfidenceRouter
    from src.v2_systems import build_v2_systems, make_llm
    ch = json.loads(CHOICE_FILE.read_text())
    guard = GuardedLLM(make_llm(), cache_only=True)
    s = build_v2_systems(guard)
    router = ConfidenceRouter(s[ch["light_path"]], s["gated"], s["tool"], s["gate"], ch["conf_threshold"],
                              ch["gate_max"], name="v2_routed")
    ev = data("eval")
    run = run_v2(router, ev, "v2_routed", guard)
    comp = compose("eval", ch["light_path"], ch["conf_threshold"], ch["gate_max"], s["gate"].threshold)
    m = run.merge(comp, on="eval_id", suffixes=("", "_comp"))
    same = (m["action"] == m["action_comp"]) & (m["n_llm_calls"] == m["n_llm_calls_comp"]) & (m["route"] == m["route_comp"])
    print(f"end-to-end router vs composed sweep point: {same.sum()}/{len(m)} identical (action, calls, route); "
          f"{guard.new_calls} new API calls")
    assert same.all()


# ------------------------------------------------------------------ figure
def plot():
    import matplotlib.pyplot as plt
    from src.utils import savefig, style_axes
    tab = pd.read_csv(C.TABLES / "v2_routing_sweep.csv")
    ch = json.loads(CHOICE_FILE.read_text())
    names = {"naive": "light path = Naive RAG", "lite": "light path = agent without grading/validation"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, ds in zip(axes, ("dev", "eval")):
        d = tab[(tab["dataset"] == ds) & np.isclose(tab["gate_max"], ch["gate_max"])]
        v1 = summary_row(load(RUNS[ds]["v1"]), data(ds), "v1")
        for i, light in enumerate(("naive", "lite")):
            s = d[d["light_path"] == light].sort_values("total_cost_usd")
            ax.plot(s["total_cost_usd"], s["behaviour_accuracy"], "-o", color=C.PALETTE[i], lw=2, ms=6,
                    mec="white", mew=1.5, label=names[light], zorder=3)
        ph1 = d[d["conf_threshold"] == 2.0].iloc[0]
        ax.scatter([v1["total_cost_usd"]], [v1["behaviour_accuracy"]], marker="s", s=60, color=C.INK_2, zorder=4)
        ax.annotate("v1 agent", (v1["total_cost_usd"], v1["behaviour_accuracy"]), textcoords="offset points",
                    xytext=(-9, 0), ha="right", va="center", fontsize=8, color=C.INK_2)
        ax.annotate("phase 1", (ph1["total_cost_usd"], ph1["behaviour_accuracy"]),
                    textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color=C.INK_2)
        c = d[d["chosen"]]
        if len(c):
            ax.scatter(c["total_cost_usd"], c["behaviour_accuracy"], s=180, facecolors="none", edgecolors=C.INK,
                       linewidths=1.5, zorder=5)
            ax.annotate("recommended", (c["total_cost_usd"].iloc[0], c["behaviour_accuracy"].iloc[0]),
                        textcoords="offset points", xytext=(0, 12), ha="center", fontsize=8, color=C.INK)
        lo, hi = ax.get_ylim()
        lo = min(lo, 0.70) if ds == "eval" else lo  # keep the 0.71 target line inside the eval panel
        ax.set_ylim(lo, hi + 0.25 * (hi - lo))  # head-room for the labels
        ax.axvline(0.75 * v1["total_cost_usd"], color=C.INK_2, lw=0.8, ls="--")
        ax.text(0.75 * v1["total_cost_usd"], ax.get_ylim()[1], " -25% cost\n vs v1 agent", fontsize=7.5,
                color=C.INK_2, va="top", ha="left")
        if ds == "eval":
            ax.axhline(0.71, color=C.INK_2, lw=0.8, ls=":")
            ax.text(ax.get_xlim()[0], 0.71, " 0.71 target", fontsize=7.5, color=C.INK_2, ha="left", va="bottom")
        title = "Dev (dev_v2, 198 queries): where the point was chosen" if ds == "dev" else \
            "Eval (frozen, 436 queries): reported only"
        style_axes(ax, title, "total cost of the set (USD)", "correct action rate")
        ax.grid(axis="x", color=C.GRID, linewidth=0.8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Confidence routing: each dot is one intent-confidence threshold (gate p <= {ch['gate_max']:.2f}); "
                 "right end = everything to the full agent", x=0.01, ha="left", fontsize=9.5, color=C.INK_2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    print(savefig(fig, "v2_routing_tradeoff"))


def main():
    ap = argparse.ArgumentParser()
    for flag in ("features", "dev-runs", "eval-runs", "sweep", "confirm", "plot"):
        ap.add_argument(f"--{flag}", action="store_true")
    ap.add_argument("--budget", type=float, default=1.0)
    a = ap.parse_args()
    if a.features:
        features()
    if a.dev_runs:
        runs("dev", a.budget)
    if a.eval_runs:
        runs("eval", 0.0)
    if a.sweep:
        sweep()
    if a.confirm:
        confirm()
    if a.plot:
        plot()


if __name__ == "__main__":
    main()
