# Intelligent Banking Customer Support Agent

**Can an agentic RAG pipeline make a banking chatbot more reliable than a plain retrieve-and-generate setup, and where does the gain actually come from?**

This project builds and evaluates a customer-support agent for a fictional retail bank. It answers two questions:

1. **Intent classification:** does a fine-tuned transformer (BERT) or an LLM beat a classic TF-IDF + Logistic Regression baseline, especially on *real* customer wording?
2. **Response generation:** does an **agentic RAG** system built in LangGraph (multi-step retrieval, evidence grading, self-validation, escalation) give more reliable, grounded answers than **naive RAG**?

The result is an evaluated agent (436 frozen test queries, two blinded human raters, plus an LLM judge), a Streamlit demo, and a FastAPI service with session memory, PII masking and human hand-over tickets.

> Final project for ADSP 32018 *NLP & Agentic AI*, University of Chicago.
> Team: Ryusei Leon Nakano, **Ziming Fang**, Szuyu Chi.

![Project overview](docs/project_overview.png)

---

## Key results

### Task 2: Response generation (436 queries, same LLM / prompt / knowledge base for every system)

| | Direct LLM | Naive RAG | **Agentic RAG** |
|---|---|---|---|
| Correct action (answer / clarify / escalate) | 0.17 | 0.57 | **0.73** (McNemar p < 0.0001 vs. Naive) |
| Escalation F1 | 0.24 | 0.38 | **0.65** |
| Human rubric: step coverage (0–2; 2 blinded raters, 100 queries) | 1.19 | **1.59** | 1.56 (n.s. vs. Naive) |
| LLM judge: step coverage (0–2; all 436 queries) | 0.32 | 1.02 | **1.10** (p = 0.03 vs. Naive) |
| Invented specifics / claimed account actions | 0% / 0% | 0% / 0% | 0% / 0% |
| LLM calls per query · median latency · total cost | 1.0 · 1.1 s · $0.08 | 1.0 · 1.4 s · $0.16 | 3.6 · 4.1 s · $0.40 |

![Correct behaviour by evaluation set](outputs/figures/task2_behaviour_by_set.png)

**What we learned**

- The agent's advantage is in **choosing the right action**, not in writing better prose. On real customer questions the knowledge base cannot answer, correct escalation rises from **12% to 52%**.
- Human raters judge the agent's replies **as good as** Naive RAG's, not better. The LLM judge ranks step coverage the same way the humans do (Spearman 0.73), but on a stricter scale.
- **Ablations:** removing any single component (classifier tool, evidence grading, hybrid retrieval, validation) changes action accuracy by less than one point. The gain comes from the overall structure: explicit evidence checks plus an escalation path. Individual parts can be dropped to save cost (e.g. no validation: 3.1 vs. 3.6 LLM calls at the same accuracy).

### Task 1: Intent classification (26 intents)

| Model | Bitext test (synthetic) | BANKING77 → Bitext (real wording) | Latency |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.999 | 0.410 | 0.05 ms |
| Fine-tuned BERT | 0.999 | 0.477 | ~6–14 ms |
| LLM few-shot | 0.944 | **0.692** (0.898 lenient) | ~600 ms |

All models saturate on synthetic data. Only the real-wording transfer set separates them, and the gap there is large.

Full tables are in [`outputs/tables/`](outputs/tables/), figures in [`outputs/figures/`](outputs/figures/), and error analyses in [`docs/task1_error_analysis.md`](docs/task1_error_analysis.md) and [`docs/task2_error_analysis.md`](docs/task2_error_analysis.md).

---

## v2 upgrade (individual extension)

The original project (everything above) is the team's work. v2 is an individual extension by Ziming Fang on top of
it, on branch `v2-escalation-routing`. Same generator (`gpt-5.4-nano`, temperature 0), same prompts, knowledge base
and frozen 436-query eval set; thresholds and models were chosen on dev data only, and every eval run was a
cache-only replay (0 new API calls) except the tuned baseline's eval run. Total new API spend: about $0.5.

| Frozen eval set (436 queries) | Agentic RAG (v1) | + escalation gate (phase 1) | + confidence routing (phase 2) |
|---|---|---|---|
| Correct action (answer / clarify / escalate) | 0.734 | 0.839 | **0.844** |
| Escalation F1 | 0.65 | 0.84 | **0.86** |
| `b77_unsupported` correctly escalated | 0.525 | 0.902 | 0.893 |
| `b77_real_inscope` / `ambiguous` | 0.60 / 0.83 | 0.60 / 0.83 | 0.63 / 0.77 |
| LLM calls per query · median latency* · total cost | 3.64 · 4.1 s · $0.398 | 3.06 · 3.9 s · $0.348 | **1.71 · 2.4 s · $0.205** |
| vs v1, exact McNemar (fixed / broken) | | 46 / 0, p = 3e-14 | 55 / 7, p = 2e-10 |

\*Latency of cached replays = measured local time + the latency of the original live LLM calls (`src/eval/v2.py`).

**Phase 1: escalation gate (effective).** A TF-IDF + logistic-regression classifier ("the knowledge base can answer"
vs "needs a human") runs after the analyse node; when it is confident (p ≥ 0.866) the query goes straight to a
human. Labels come from the reviewed BANKING77→Bitext mapping; trained on BANKING77 *train* only, after removing
near-duplicates (char TF-IDF cosine ≥ 0.90) of the eval and dev sets, plus 3,900 Bitext train queries as answerable
examples. Chosen over MiniLM and BERT features on a grouped holdout (recall 0.80 at ≤ 1% false escalation,
0.3 ms per query). It fixed 46 queries (40 were clarifying questions on unsupported requests) and broke none.
Switch: `AgenticConfig(use_escalation_gate=True)`; off by default, identical to v1.

**Phase 2: confidence routing (partly effective).** Before any LLM call, a router uses the intent classifier's
confidence and the gate probability to send confident, answerable requests to a light path and the rest to the
phase-1 agent. An 80-point sweep (`outputs/tables/v2_routing_sweep.csv`, figure below) with the working point
chosen on dev by a pre-set rule (accuracy within 1 point of phase 1, lowest cost) cut cost by 49% at the same
accuracy. But the chosen point is degenerate (confidence threshold 0): the saving comes from dropping the grading
and validation steps for every query the gate does not escalate, not from confidence routing; the intent
confidence never improved accuracy. Naive RAG as the light path lost 1-8 points.

![Routing trade-off](outputs/figures/v2_routing_tradeoff.png)

**Phase 3: fair baseline (the most important finding).** In v1 only the agent's prompts were tuned on the 48-query
dev set. Tuning the Naive RAG prompt the same way (`prompts/naive_rag_v2a.md`: the same action-order guidance the
agent got; one iteration; CHANGELOG) changes the picture:

| Frozen eval set | Naive RAG v1 | **Naive RAG, tuned** | Agentic RAG v1 | v2 routed agent |
|---|---|---|---|---|
| Correct action | 0.573 | **0.810** | 0.734 | 0.844 |
| Escalation F1 | 0.38 | 0.80 | 0.65 | 0.86 |
| `b77_unsupported` / `ambiguous` | 0.12 / 0.83 | 0.84 / 0.67 | 0.52 / 0.83 | 0.89 / 0.77 |
| LLM calls · median latency · cost | 1.0 · 1.4 s · $0.158 | 1.0 · 1.3 s · $0.189 | 3.64 · 4.1 s · $0.398 | 1.71 · 2.4 s · $0.205 |

The tuned baseline beats the v1 agent (59 vs 26 discordant queries, exact McNemar p = 0.0004): most of the v1
agent's reported gain over Naive RAG came from prompt tuning, not from the agent architecture. The v2 agent is
still ahead of the tuned baseline (0.844 vs 0.810), but the difference is not significant (35 vs 20, p = 0.058), and
the tuned baseline is cheaper and faster.

**Limitations.** (1) The gate's gain is in-distribution: the unsupported eval queries come from the same 61
BANKING77 intents as its training data (different split), so it does not show detection of new kinds of
unanswerable requests. (2) Dropping validation removes a safety check; the automatic red-flag rates stay at 0%, but
reply quality was not re-rated by humans or the judge. (3) Phase 2 moved 2 of 30 ambiguous queries from clarify to
answer. (4) The dev set is small (198 queries; 8 out-of-domain, 8 ambiguous). (5) The Naive RAG prompt got one
tuning iteration, the agent's three.

Code: `src/rag/escalation_gate.py`, `src/rag/router.py`, `src/eval/v2.py`, `src/v2_systems.py`, `scripts/v2_*.py`,
`tests/test_v2.py` (38 offline tests in total). Tables: `outputs/tables/v2_*.csv`.

## How the agent works

```
              +-----------+   not banking / prompt injection
   query ---> |  analyze  |------------------------------------------------+
              +-----------+                                                 |
                    | intent (Task-1 classifier tool), sub-questions,        |
                    v search query, needs_clarification                     |
              +-----------+        +---------+  none relevant & rounds left |
              | retrieve  |------->|  grade  |--------> rewrite --+         |
              +-----------+        +---------+                    |         |
                    ^                   | >=1 relevant            |         |
                    +-------------------|-------------------------+         |
                                        v            none relevant, no rounds left
                                  +----------+ ---------------------------> escalate
                                  | generate |<-----+                       |
                                  +----------+      | fail & 0 revisions    |
                                        v           |                       |
                                  +----------+------+                       |
                                  | validate |--- fail after 1 revision --> escalate
                                  +----------+                              |
                                        | pass                              v
                                       END <--------------------------------+
```

Design choices:

- **Bounded loops:** at most 2 retrieval rounds and 1 revision, so cost and latency stay predictable.
- **Classifier as a tool:** the Task-1 intent model is used as a *metadata filter* for retrieval only when it is confident. Low-confidence predictions fall back to unfiltered search, so a wrong intent doesn't propagate.
- **Hybrid retrieval:** dense embeddings (`all-MiniLM-L6-v2`) + BM25, fused with Reciprocal Rank Fusion. This helps with typos and exact banking terms.
- **Grading (CRAG-style) and validation (Self-RAG / Reflexion-style)** are separate LLM calls, so each one can be switched off for ablation.
- **Three possible actions:** `answer`, `clarify` or `escalate`. The agent never claims to have performed an account action.

Implementation: [`src/rag/agentic_rag.py`](src/rag/agentic_rag.py). Baselines: [`src/rag/systems.py`](src/rag/systems.py).

---

## Evaluation design

- **Leakage-aware split** of the Bitext data. Near-duplicate templates are kept on the same side, and the knowledge base is built from the train split only ([`src/data/split.py`](src/data/split.py)).
- **Frozen evaluation set (436 queries)** in six slices: Bitext core, Bitext hard, real BANKING77 in-scope, real BANKING77 *unsupported* (should escalate), out-of-domain, and ambiguous (should clarify).
- **Automatic checks:** expected action, escalation precision/recall, invented specifics, claimed account actions, cost and latency ([`src/eval/harness.py`](src/eval/harness.py)).
- **Human evaluation:** 100 queries × 3 systems, rated blind by 2 raters on relevance, step coverage, clarity, groundedness and safety. Inter-rater agreement is reported with Cohen's κ before and after calibration ([`docs/human_rating_guide.md`](docs/human_rating_guide.md)).
- **LLM-as-judge:** a different model family scores all 436 answers and is validated against the human scores ([`src/eval/judge.py`](src/eval/judge.py)).
- **Statistics:** McNemar test for action accuracy, Wilcoxon signed-rank test for rubric scores.
- **Reproducibility:** temperature 0, versioned prompts ([`prompts/`](prompts/) + `CHANGELOG.md`), and every LLM call cached on disk. All run outputs are committed in [`outputs/runs/`](outputs/runs/).

---

## Quick start

```bash
git clone https://github.com/zfang75/banking-support-agent.git
cd banking-support-agent
pip install -r requirements.txt
```

### Demo (no API key needed)

```bash
streamlit run app/streamlit_app.py
```

**Replay mode** (the default) shows the frozen evaluation runs with full agent traces, at no cost. **Live mode** sends new messages to the LLM. A recorded demo is in [`docs/demo/demo_backup.mp4`](docs/demo/demo_backup.mp4).

### API service

```bash
uvicorn app.api:app --port 8000
```

or with Docker:

```bash
docker build -t acme-support .
docker run -p 8000:8000 -e LLM_PROVIDER=openai -e LLM_MODEL=<model> -e OPENAI_API_KEY=... acme-support
```

| Endpoint | Description |
|---|---|
| `POST /chat` | `{"session_id": "...", "message": "..."}` → action, reply, intent, masked PII types, cost, latency. An escalation also returns a hand-over ticket (masked transcript + agent trace). |
| `GET /health` | Liveness check |
| `GET /version` | Model, prompt versions, agent config and knowledge-base version |
| `GET /metrics` | Monitored rates: action mix, no-evidence rate, validator escalations, latency, cost |

The serving layer ([`src/serving.py`](src/serving.py)) runs exactly the configuration that was evaluated. It adds:

- **Short-term session memory** with a turn limit and TTL.
- **A clarify loop:** after a clarifying question, the follow-up is merged with the original question.
- **Hand-over:** once a session is escalated, later messages no longer reach the LLM.
- **PII masking:** card numbers, IBANs, emails and phone numbers are masked before any LLM call or log write.

### LLM configuration

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `openai` · `anthropic` · `openai_compatible` (Groq, Ollama, vLLM, …) · `mock` (offline, default) |
| `LLM_MODEL` | Model name. The reported runs used `gpt-5.4-nano` for all systems and Claude Sonnet 5.5 as the judge. |
| `LLM_BASE_URL`, `LLM_API_KEY` | For OpenAI-compatible endpoints |
| `PRICE_IN_PER_M`, `PRICE_OUT_PER_M` | USD per 1M tokens, for the cost columns |

### Tests

```bash
python scripts/make_standin_bitext.py        # synthetic stand-in data with the Bitext schema
LLM_PROVIDER=mock python -m pytest tests -q   # 21 offline tests
```

The tests cover split integrity, a train-only knowledge base, prompt rendering, every agent branch, rating/judge helpers, and the serving layer (memory, masking, hand-over, API).

---

## Repository structure

```
app/                 streamlit_app.py (demo) · api.py (FastAPI service)
src/
  data/              load · leakage-aware split · evaluation-set construction
  eda/               all EDA tables and figures
  classify/          TF-IDF + LR · fine-tuned BERT · LLM few-shot · metrics
  rag/               retriever (dense + BM25 + RRF) · Direct / Naive RAG · Agentic RAG (LangGraph)
  llm/               provider-agnostic client with disk cache and token/cost/latency tracking · prompt loader
  eval/              evaluation harness · LLM judge, human rating sheets, Cohen's kappa
  serving.py         frozen agent, session memory, PII masking, turn log, metrics
notebooks/           01 split → 02 EDA → 03 TF-IDF → 04 eval set + Naive RAG → 05 Agentic RAG + ablations
                     → 06 BERT + LLM few-shot → 07 final evaluation   (notebooks/py/ = text versions)
prompts/             versioned prompts + CHANGELOG
data/                processed splits, frozen eval set, human ratings, BANKING77 → Bitext intent mapping
outputs/             runs/ (raw JSONL evidence) · tables/ · figures/
docs/                error analyses, rating guide, project overview, demo video
tests/               offline test suite
Dockerfile           API image (CPU-only torch)
```

---

## Data

- **Bitext Retail Banking:** 25,545 synthetic Q/A pairs, 26 intents, CDLA-Sharing-1.0. [Hugging Face](https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset)
- **BANKING77:** real customer queries, 77 intents (Casanueva et al., 2020), mapped to the Bitext intents for transfer evaluation. [GitHub](https://github.com/PolyAI-LDN/task-specific-datasets) · [Hugging Face](https://huggingface.co/datasets/PolyAI/banking77)

## References

Lewis et al. 2020 (RAG) · Yan et al. 2024 (Corrective RAG) · Asai et al. 2023 (Self-RAG) · Yao et al. 2023 (ReAct) · Shinn et al. 2023 (Reflexion) · Devlin et al. 2019 (BERT) · Reimers & Gurevych 2019 (Sentence-BERT) · Robertson & Zaragoza 2009 (BM25) · Cormack et al. 2009 (RRF) · Es et al. 2024 (RAGAS) · Zheng et al. 2023 (LLM-as-a-judge) · LangGraph documentation.

## Acknowledgements

Originally developed as a team project for ADSP 32018 at the University of Chicago by Ryusei Leon Nakano, Ziming Fang and Szuyu Chi; Ziming Fang now maintains this repository as a personal project. AI assistance used during development is disclosed in the final report, as required by course policy.
