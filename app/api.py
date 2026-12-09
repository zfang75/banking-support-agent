"""HTTP service for the support agent (FastAPI).   Run:  uvicorn app.api:app --port 8000
Docker:  docker build -t acme-support . && docker run -p 8000:8000 -e OPENAI_API_KEY=... acme-support

Endpoints
  POST /chat     {"session_id": "...", "message": "..."} -> action (answer / clarify / escalate), reply, intent,
                 masked PII types, cost, latency; a hand-over also returns a ticket (masked transcript + trace)
  GET  /health   liveness
  GET  /version  model, prompt versions, agent configuration, knowledge-base version (logged with every answer)
  GET  /metrics  what the maintenance plan monitors: action mix, no-evidence rate, validator escalations, latency, cost

The service is stateless apart from short-term session memory (src/serving.py); in production the memory moves to
Redis and the turn log to the bank's log pipeline, so several replicas can run behind the gateway.
Set LLM_PROVIDER=mock to run it without an API key (offline smoke test).
"""
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src import config as C  # noqa: E402
from src.serving import SupportService, build_systems  # noqa: E402


class ChatIn(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=2000)


def create_app(service: SupportService | None = None) -> FastAPI:
    app = FastAPI(title="ACME Bank support agent", version="1.0",
                  description="University project prototype (ADSP 32018). Fictional bank; no real accounts.")

    @lru_cache(maxsize=1)
    def svc() -> SupportService:
        if service is not None:
            return service
        _, _, agent, tool_name = build_systems()
        return SupportService(agent, log_path=C.OUTPUTS / "logs" / "api_turns.jsonl",
                              intent_tool_name=tool_name, model=f"{agent.llm.provider}/{agent.llm.model}")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/version")
    def version():
        s = svc()
        a = s.agent
        return {"model": s.model, "intent_tool": s.intent_tool_name,
                "prompts": {k: p.version for k, p in getattr(a, "p", {}).items()},
                "config": getattr(getattr(a, "cfg", None), "__dict__", {}),
                "kb_version": getattr(getattr(a, "dense", None), "kb", None).attrs.get("version")
                if getattr(a, "dense", None) is not None else None}

    @app.post("/chat")
    def chat(body: ChatIn):
        try:
            return svc().turn(body.session_id, body.message)
        except Exception as e:  # never leak a stack trace to the customer; hand over instead
            raise HTTPException(status_code=503, detail=f"agent unavailable, route to a human ({type(e).__name__})")

    @app.get("/metrics")
    def metrics():
        return svc().metrics()

    return app


app = create_app()   # the agent is built on the first request, so importing this module is cheap
