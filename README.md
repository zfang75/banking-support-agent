# Intelligent Banking Customer Support Agent
**ADSP 32018 · NLP & Agentic AI · Final project** — a comparative study of intent classification and
grounded response generation for a (fictional) retail bank.

**Team:** Ryusei Leon Nakano, Ziming Fang, Szuyu Chi · University of Chicago

| Task | Baseline (champion) | Challenger(s) | Main metrics |
|---|---|---|---|
| 1 · Intent classification (26 intents) | TF-IDF + Logistic Regression | fine-tuned BERT · LLM few-shot | Accuracy, Macro-F1, per-flag robustness, BANKING77 transfer, latency |
| 2 · Response generation | Naive RAG (retrieve once → generate) | **Agentic RAG** (LangGraph: analyse → classifier tool → hybrid retrieve → grade → rewrite → generate → validate → revise / escalate) | behaviour accuracy, escalation F1, rubric (human + LLM judge), invented-specifics rate, cost, latency |

Direct LLM (no retrieval) is kept as a reference lower bound. Ablations switch off each agentic component.

## Results (frozen eval set, 436 queries; full write-up in the report)

| | Direct LLM | Naive RAG | **Agentic RAG** |
|---|---|---|---|
| Correct action (answer / clarify / escalate) | 0.17 | 0.57 | **0.73** (McNemar p < 0.0001 vs Naive) |
| Escalation F1 | 0.24 | 0.38 | **0.65** |
| Human rubric, step coverage (0-2, 2 blinded raters, 100 queries) | 1.19 | 1.59 | 1.56 (n.s. vs Naive) |
| LLM judge (Claude Sonnet 5.5), step coverage (0-2, all 436 queries) | 0.32 | 1.02 | 1.10 (p = 0.03 vs Naive) |
| Invented specifics / claimed account actions | 0% / 0% | 0% / 0% | 0% / 0% |
| LLM calls · median latency · cost (436 queries) | 1.0 · 1.1 s · $0.08 | 1.0 · 1.4 s · $0.16 | 3.6 · 4.1 s · $0.40 |

Task 1 on real BANKING77 wording: TF-IDF 0.410, BERT 0.477, LLM few-shot 0.692 (0.898 lenient); all ≈ 1.0 on Bitext.
The agent's gain is in **choosing the action** (largest on unsupported real queries: 12% → 52% escalated);
human raters judge its replies as good as Naive RAG's, not better. The LLM judge ranks step coverage like the humans
(Spearman 0.73) on a stricter scale, and its behaviour score matches the strict expected-action label on 98.9% of
answers, so it confirms the automatic result rather than adding an independent one. Tables: `outputs/tables/`, figures: `outputs/figures/`.

**Demo:** `streamlit run app/streamlit_app.py` → Replay mode needs no API key (frozen outputs); backup video
`docs/demo/demo_backup.mp4`.
**API:** `uvicorn app.api:app --port 8000` (or `docker build -t acme-support . && docker run -p 8000:8000 -e OPENAI_API_KEY=... acme-support`)
serves the frozen agent at `POST /chat` with session memory, PII masking and hand-over tickets; `/version` and
`/metrics` expose the prompt versions and the monitored rates (`src/serving.py`). `LLM_PROVIDER=mock` runs it offline.
Error analyses: `docs/task1_error_analysis.md`, `docs/task2_error_analysis.md`.

## Repository map (who owns what)
```
data/mappings/       banking77_to_bitext.csv (C reviews) · out_of_domain_queries.csv · ambiguous_queries.csv (C extends)
data/processed/      FROZEN: bitext_splits.parquet, split_manifest.json, eval_sets.parquet, human_eval_subset.csv
prompts/             versioned prompts + CHANGELOG.md   (never edit a prompt that produced reported results)
src/data/            load.py · split.py (leakage-aware split) · eval_sets.py
src/eda/eda.py       every EDA table/figure the rubric asks for
src/classify/        tfidf_lr.py · bert.py · llm_fewshot.py · metrics.py            (owner C)
src/rag/             retriever.py · systems.py (Direct, Naive RAG) · agentic_rag.py   (owner B)
src/llm/             client.py (one client, disk cache, tokens/cost/latency) · prompts.py
src/eval/            harness.py (run any system, auto checks) · judge.py (LLM judge, human sheet, kappa)
notebooks/           01 split · 02 EDA · 03 TF-IDF · 04 eval set + Naive RAG · 05 Agentic RAG + ablations
                     06 BERT + LLM few-shot · 07 final evaluation            (py/ = same notebooks as text, for git diffs)
app/streamlit_app.py demo (Szuyu): replay mode (no key) + live mode · app/api.py FastAPI service
src/serving.py       frozen agent factory, session memory, PII masking, turn log, metrics · Dockerfile
tests/               offline tests (21): split integrity, KB train-only, prompt rendering, agent branches, rating and
                     judge helpers, serving (memory, masking, hand-over, API)
docs/                phase status notes, error analyses, rating guide, demo video
```

## Quick start (Google Colab, T4 GPU)
```python
!git clone https://github.com/sh1or1tama1/banking-support-agent.git
%cd banking-support-agent
!pip -q install -r requirements.txt
```
Then open the notebooks in order. **01 is run once by A and the outputs are committed — nobody re-runs it.**

### LLM API (important)
Claude Pro / ChatGPT Plus subscriptions do **not** include API access. Create an API key (OpenAI or
Anthropic console), add a small prepaid credit with a spending limit, and store the key in Colab →
🔑 Secrets as `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. Then set:
```python
os.environ["LLM_PROVIDER"] = "openai"            # or "anthropic"
os.environ["LLM_MODEL"] = "<cheapest current small model>"   # SAME model for every Task-2 system
os.environ["PRICE_IN_PER_M"] = "<usd>"; os.environ["PRICE_OUT_PER_M"] = "<usd>"   # for the cost column
```
Every call is cached in `outputs/llm_cache/`, so re-running a notebook is free. Use `LIMIT = 20` for
development runs; run the full eval set only when prompts are frozen. `LLM_PROVIDER=mock` runs
everything offline with fake answers (for testing code only).

## Team rules that protect the grade
1. **Never look at / tune on the test split or `eval_sets.parquet`.** Tune on `val` and on dev runs only.
2. Same LLM, temperature 0, same policy prompt, same knowledge base, same eval set for every Task-2 system.
3. Prompt change → new file `*_v2.md` + a line in `prompts/CHANGELOG.md`; new run tag.
4. Commit run files (`outputs/runs/*.jsonl`) — they are the evidence behind every number in the report.
5. Disclose AI assistance (course policy): list tools + versions in the report's acknowledgements.

## Tests
```bash
python scripts/make_standin_bitext.py      # fake data with the Bitext schema (offline only)
LLM_PROVIDER=mock python -m pytest tests -q
```

## Data & licences
- Bitext Retail Banking (synthetic, 25,545 Q/A pairs, 26 intents) — CDLA-Sharing-1.0 —
  https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset
- BANKING77 (real customer queries, 77 intents; Casanueva et al., 2020) —
  https://github.com/PolyAI-LDN/task-specific-datasets · https://huggingface.co/datasets/PolyAI/banking77
- Background: Bitext, *From General-Purpose LLMs to Verticalized Enterprise Models* (blog).

## References (methods)
LangGraph documentation · Lewis et al. 2020 (RAG) · Yan et al. 2024 (Corrective RAG) · Asai et al. 2023
(Self-RAG) · Yao et al. 2023 (ReAct) · Shinn et al. 2023 (Reflexion) · Devlin et al. 2019 (BERT) ·
Reimers & Gurevych 2019 (Sentence-BERT) · Robertson & Zaragoza 2009 (BM25) · Cormack et al. 2009 (RRF) ·
Es et al. 2024 (RAGAS) · Zheng et al. 2023 (LLM-as-a-judge).
