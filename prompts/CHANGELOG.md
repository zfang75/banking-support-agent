# Prompt changelog

Every prompt change gets a new file (`*_v2.md`) and a line here. Never edit a prompt that already
produced reported results; the run files record which version they used.

| Date | File | Version | Change | Why | Author |
|---|---|---|---|---|---|
| 2026-11-08 | policy_v1.md | policy_v1 | Initial shared policy (rules + JSON output) | Same rules for every Task-2 system | Team (AI-assisted, Claude) |
| 2026-11-08 | direct_llm_v1.md | direct_llm@v1 | Initial | Reference system (no retrieval) | Team (AI-assisted, Claude) |
| 2026-11-08 | naive_rag_v1.md | naive_rag@v1 | Initial | Baseline / champion | Team (AI-assisted, Claude) |
| 2026-11-08 | agentic_{analyze,grade,rewrite,generate,validate}_v1.md | agentic_*@v1 | Initial v0 agent prompts | Challenger scaffold; B iterates to v2 on dev runs | Team (AI-assisted, Claude) |
| 2026-11-08 | judge_v1.md | judge@v1 | Rubric identical to the human sheet | LLM-as-a-judge validated against human scores | Team (AI-assisted, Claude) |
| 2026-12-01 | (judge call, no prompt change) | judge@v1 | An answer missing any rubric key is asked again with max_tokens 800 instead of 200 | First Colab run: 22% of judge replies were cut off mid-JSON and parsed as empty, more often for the longer RAG replies | Report lead (AI-assisted, Claude) |
| 2026-11-23 | agentic_analyze_v2.md | agentic_analyze@v2 | `needs_clarification` only when no task is named, with examples; vague banking messages count as banking | v1 flagged 29/48 dev queries as vague, which sent clear requests to clarify and skipped rewrite/escalate | Ziming (AI-assisted, Claude) |
| 2026-11-23 | agentic_grade_v2.md | agentic_grade@v2 | Relevant only if the snippet resolves the same situation (ATM dispute ≠ card-payment dispute, etc.) | v1 accepted look-alike snippets for unsupported requests | Ziming (AI-assisted, Claude) |
| 2026-11-23 | agentic_generate_v2.md | agentic_generate@v2 | Explicit action order (clarify if vague → answer if covered → escalate); never ask for secrets in chat | v1 asked clarifying questions on clear, covered requests and on unsupported ones | Ziming (AI-assisted, Claude) |
| 2026-11-23 | agentic_validate_v2.md | agentic_validate@v2 | Checklist with quoted evidence; verdict derived from the checks; knows it speaks for ACME Bank | v1 failed good answers for naming ACME Bank, menu names and placeholder names, then escalated them | Ziming (AI-assisted, Claude) |

**v2 tuning record** (dev set only, `data/processed/dev_queries.parquet`, 48 queries, never the eval set; tool = TF-IDF, threshold 0.6). Three iterations before freezing on 2026-11-23; no reported result uses the intermediate versions.

| Run (outputs/runs/dev/) | Behaviour accuracy | Escalation F1 |
|---|---|---|
| naive_rag | 0.708 | 0.667 |
| agentic_v1 | 0.688 | 0.690 |
| agentic_v2a (first draft) | 0.729 | 0.765 |
| agentic_v2b (+ examples, action order) | 0.792 | 0.737 |
| agentic_v2 (frozen: checklist validator) | 0.875 | 0.813 |

`agentic_rewrite` stays at v1. `policy_v1` is unchanged, so all Task 2 systems still share the same rules. **Agent prompts frozen at v2.**

## v2 upgrade (individual extension, Ziming)

| Date | File | Version | Change | Why | Author |
|---|---|---|---|---|---|
| 2026-12-26 | naive_rag_v2a.md | naive_rag@v2a | Explicit action order (clarify only if no task is named, with the same examples as agentic_analyze@v2; answer if the snippets cover the request; otherwise escalate, incl. pending / failed / unrecognised transactions); never ask for secrets in chat | Phase 3 fair baseline: the v1 baseline was never tuned while the agent was. v1 asked clarifying questions on 13 of 48 dev queries that named a task | Ziming (AI-assisted, Claude) |

**Naive RAG tuning record** (same 48-query dev set and procedure as the agent; never the eval set; policy_v1, KB,
dense retriever and k=3 unchanged). One iteration, frozen at v2a on 2026-12-26 (the agent had three):

| Run (outputs/runs/dev/) | Behaviour accuracy | Escalation F1 |
|---|---|---|
| naive_rag (v1) | 0.708 | 0.667 |
| naive_rag_v2a (frozen) | 0.896 | 0.857 |
| agentic_v2 (agent, frozen, for reference) | 0.875 | 0.813 |

`naive_rag_v1.md` is unchanged; every v1 result still uses it.
