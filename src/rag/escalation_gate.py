"""v2 escalation gate: a cheap binary classifier, "the knowledge base can answer this" (0) vs "needs a human" (1).

Why: on real BANKING77 requests that the Bitext knowledge base cannot cover (eval set `b77_unsupported`), the frozen
agent escalates only 52% of the time; most misses are clarifying questions. The gate is a supervised shortcut for
that failure: after the analyse node, a confident "needs a human" goes straight to hand-over.

Labels come from the reviewed mapping `data/mappings/banking77_to_bitext.csv`:
  mapped to a Bitext intent (confidence high/medium)   -> 0  (answerable)
  bitext_intent == UNSUPPORTED (high/medium)           -> 1  (escalate)
  confidence == low                                    -> dropped (same rule as the eval set)

Leakage rules (the eval set's BANKING77 queries come from the BANKING77 *test* split):
  - train only on BANKING77 *train*;
  - drop training rows that are near-duplicates (char n-gram TF-IDF cosine >= 0.90, the project's standard) of any
    eval-set query or of any query in the 48-query dev set (whose 16 BANKING77 rows come from BANKING77 train);
  - hold out 20% of BANKING77 train by near-duplicate *group* (StratifiedGroupKFold by intent), so the held-out fold
    used for model selection and the threshold has no near-copies in the gate's training fold.

Three feature sets, simplest first: word TF-IDF, MiniLM sentence embeddings (the retriever's encoder), and the
mean-pooled hidden states of the project's fine-tuned intent BERT. Each feeds a logistic regression.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from .. import config as C
from ..data.eval_sets import load_b77_mapping
from ..data.split import _char_vectorizer, _leader_cluster
from ..utils import normalize

GATE_FILE = C.OUTPUTS / "escalation_gate.joblib"
KINDS = ("tfidf_lr", "sbert_lr", "bert_lr")


# ------------------------------------------------------------------ data
def gate_labels(b77: pd.DataFrame, split: str = "train") -> pd.DataFrame:
    """BANKING77 rows of one split with the binary label y (1 = needs a human). Low-confidence intents dropped."""
    m = load_b77_mapping(strict=False)  # high + medium only
    d = b77[b77["b77_split"] == split].merge(m[["b77_intent", "bitext_intent", "confidence"]], on="b77_intent")
    d["y"] = (d["bitext_intent"] == "UNSUPPORTED").astype(int)
    return d.reset_index(drop=True)


def max_similarity(texts: list[str], against: list[str]) -> np.ndarray:
    """For each text: the max char n-gram TF-IDF cosine to any text in `against` (vectoriser fit on both)."""
    if not len(texts) or not len(against):
        return np.zeros(len(texts))
    vec = _char_vectorizer().fit(list(texts) + list(against))
    A, B = vec.transform(texts), vec.transform(against)
    out = np.zeros(len(texts))
    for i in range(0, len(texts), 2000):  # chunk to bound memory
        out[i:i + 2000] = (A[i:i + 2000] @ B.T).max(axis=1).toarray().ravel()
    return out


def build_gate_data(b77: pd.DataFrame, eval_queries: list[str], dev_queries: list[str],
                    threshold: float = C.NEAR_DUP_THRESHOLD, n_folds: int = 5,
                    seed: int = C.SEED) -> tuple[pd.DataFrame, dict]:
    """Labelled BANKING77-train rows with `gate_split` in {train, holdout}, and a leakage report."""
    raw = b77[b77["b77_split"] == "train"]
    d = gate_labels(b77, "train")
    report = {"b77_train_rows": int(len(raw)), "dropped_low_confidence_intent": int(len(raw) - len(d))}

    sim_eval = max_similarity(d["text"].tolist(), list(eval_queries))
    sim_dev = max_similarity(d["text"].tolist(), list(dev_queries))
    d["max_sim_eval"], d["max_sim_dev"] = sim_eval.round(4), sim_dev.round(4)
    norm_eval = {normalize(q) for q in eval_queries}
    report["eval_exact_duplicates"] = int(d["text"].map(normalize).isin(norm_eval).sum())
    report["eval_near_duplicates_dropped"] = int((sim_eval >= threshold).sum())
    report["dev_near_duplicates_dropped"] = int(((sim_dev >= threshold) & (sim_eval < threshold)).sum())
    dropped = d[(sim_eval >= threshold) | (sim_dev >= threshold)]
    d = d[(sim_eval < threshold) & (sim_dev < threshold)].reset_index(drop=True)

    # near-duplicate groups inside each intent, then a grouped, intent-stratified 1-in-n_folds holdout
    d["norm_text"] = d["text"].map(normalize)
    gid = {}
    for intent, sub in d.groupby("b77_intent", sort=True):
        uniq = sorted(sub["norm_text"].unique())
        for t, lab in zip(uniq, _leader_cluster(uniq, threshold)):
            gid[(intent, t)] = f"{intent}::{lab:04d}"
    d["group_id"] = [gid[(i, t)] for i, t in zip(d["b77_intent"], d["norm_text"])]
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    hold_idx = next(iter(sgkf.split(d, d["b77_intent"], groups=d["group_id"])))[1]
    d["gate_split"] = "train"
    d.loc[hold_idx, "gate_split"] = "holdout"

    report.update(
        rows_after_filtering=int(len(d)),
        gate_train_rows=int((d["gate_split"] == "train").sum()),
        holdout_rows=int((d["gate_split"] == "holdout").sum()),
        escalate_share_train=round(float(d.loc[d["gate_split"] == "train", "y"].mean()), 4),
        escalate_share_holdout=round(float(d.loc[d["gate_split"] == "holdout", "y"].mean()), 4),
        n_intents=int(d["b77_intent"].nunique()),
    )
    return d.drop(columns=["norm_text"]), {"report": report, "dropped": dropped}


def bitext_negatives(splits: pd.DataFrame, avoid_queries: list[str], per_intent: int = 150,
                     threshold: float = C.NEAR_DUP_THRESHOLD, seed: int = C.SEED) -> tuple[pd.DataFrame, dict]:
    """Extra "answerable" (y=0) training rows from the Bitext TRAIN split, i.e. the knowledge base itself.

    BANKING77 is 82% "needs a human", so a gate trained on it alone learns "banking wording -> escalate" and fires on
    Bitext's synthetic phrasing. Rows near-duplicate (>= threshold) to any query in `avoid_queries` (the eval set, the
    dev set and the Bitext VAL queries used to pick the threshold) are removed first; then `per_intent` rows are
    sampled from each of the 26 intents."""
    tr = splits[splits["split"] == "train"].reset_index(drop=True)
    sim = max_similarity(tr["instruction"].tolist(), list(avoid_queries))
    keep = tr[sim < threshold]
    pick = keep.sample(frac=1.0, random_state=seed).groupby("intent", sort=True).head(per_intent)
    out = pd.DataFrame({"b77_id": pick["row_id"].values, "text": pick["instruction"].values, "b77_intent": None,
                        "bitext_intent": pick["intent"].values, "y": 0, "gate_split": "train", "source": "bitext_train"})
    report = {"bitext_train_rows": int(len(tr)), "bitext_near_duplicates_removed": int((sim >= threshold).sum()),
              "bitext_negatives_used": int(len(out)), "bitext_per_intent": per_intent}
    return out, report


# ------------------------------------------------------------------ features
_ENCODERS: dict = {}  # lazily loaded, shared across gates (loading BERT once per process)


def _sbert(model_name: str):
    key = ("sbert", model_name)
    if key not in _ENCODERS:
        from sentence_transformers import SentenceTransformer
        _ENCODERS[key] = SentenceTransformer(model_name, device="cpu")
    return _ENCODERS[key]


def _bert(model_dir: str):
    key = ("bert", model_dir)
    if key not in _ENCODERS:
        from transformers import AutoModel, AutoTokenizer
        _ENCODERS[key] = (AutoTokenizer.from_pretrained(model_dir), AutoModel.from_pretrained(model_dir).eval())
    return _ENCODERS[key]


def _bert_mean_pool(texts: list[str], model_dir: str, batch_size: int = 64, max_length: int = 64) -> np.ndarray:
    import torch
    tok, model = _bert(model_dir)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], truncation=True, max_length=max_length, padding=True, return_tensors="pt")
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
            out.append(torch.nn.functional.normalize(v, dim=-1).numpy())
    return np.vstack(out).astype(np.float32)


# ------------------------------------------------------------------ the gate
@dataclass
class EscalationGate:
    """p(needs a human | query). `gate(query) -> float` is the callable the agent uses."""
    kind: str = "tfidf_lr"
    reg: float = 1.0  # inverse L2 strength of the logistic regression
    threshold: float = 0.5  # set from dev data by choose_threshold(); the agent may override it in its config
    sbert_model: str = C.EMBED_MODEL
    bert_dir: str = str(C.OUTPUTS / "bert_intent")
    meta: dict = field(default_factory=dict)
    clf: LogisticRegression | None = None
    tfidf: TfidfVectorizer | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")

    def features(self, texts: list[str], fit: bool = False):
        texts = [str(t) for t in texts]
        if self.kind == "tfidf_lr":
            if fit:
                self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
                return self.tfidf.fit_transform(texts)
            return self.tfidf.transform(texts)
        if self.kind == "sbert_lr":
            return _sbert(self.sbert_model).encode(texts, batch_size=128, normalize_embeddings=True,
                                                   show_progress_bar=False).astype(np.float32)
        return _bert_mean_pool(texts, self.bert_dir)

    def fit(self, texts: list[str], y, X=None) -> "EscalationGate":
        X = self.features(texts, fit=True) if X is None else X
        self.clf = LogisticRegression(C=self.reg, class_weight="balanced", max_iter=5000, random_state=C.SEED)
        self.clf.fit(X, np.asarray(y))
        return self

    def predict_proba(self, texts: list[str], X=None) -> np.ndarray:
        X = self.features(texts) if X is None else X
        return self.clf.predict_proba(X)[:, list(self.clf.classes_).index(1)]

    def __call__(self, query: str) -> float:
        return float(self.predict_proba([query])[0])

    def latency_ms(self, queries: list[str]) -> float:
        """Median single-query latency (batch size 1, CPU), the way the agent calls it."""
        self(queries[0])  # warm-up (loads the encoder)
        ts = []
        for q in queries:
            t0 = time.perf_counter()
            self(q)
            ts.append((time.perf_counter() - t0) * 1000)
        return float(np.median(ts))

    def save(self, path=GATE_FILE) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path=GATE_FILE) -> "EscalationGate":
        return joblib.load(path)


# ------------------------------------------------------------------ threshold
def recall_at_fpr(p_pos: np.ndarray, negatives: dict[str, np.ndarray], max_fpr: float = 0.03,
                  min_threshold: float = 0.5) -> dict:
    """Lowest threshold t >= min_threshold whose false-escalation rate is <= max_fpr on EVERY negative group
    (an answerable query escalates when p >= t); returns t, recall on the positives and each group's rate."""
    cands = np.unique(np.concatenate([p_pos, *negatives.values(), [min_threshold, 1.0 + 1e-9]]))
    cands = cands[cands >= min_threshold]
    for t in cands:  # ascending: the first feasible t gives the highest recall
        fprs = {k: float((v >= t).mean()) for k, v in negatives.items()}
        if all(f <= max_fpr for f in fprs.values()):
            return {"threshold": float(t), "recall": float((p_pos >= t).mean()),
                    **{f"fpr_{k}": round(f, 4) for k, f in fprs.items()}}
    return {"threshold": float("inf"), "recall": 0.0, **{f"fpr_{k}": 0.0 for k in negatives}}
