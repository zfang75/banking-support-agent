# Support-agent API (FastAPI).  Build: docker build -t acme-support .
# Run:   docker run -p 8000:8000 -e OPENAI_API_KEY=... acme-support      (or -e LLM_PROVIDER=mock for a smoke test)
# The image holds code, prompts and the frozen knowledge-base split; model weights are mounted or downloaded at start.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models/hf
WORKDIR /srv

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY src/ src/
COPY app/ app/
COPY prompts/ prompts/
COPY data/processed/bitext_splits.parquet data/processed/split_manifest.json data/processed/
# Optional: the fine-tuned intent model (outputs/bert_intent/) is mounted at run time:
#   docker run -v $PWD/outputs/bert_intent:/srv/outputs/bert_intent ...
# Without it the agent uses the LLM's own intent (the no-classifier ablation, same accuracy in Table 5.4).

RUN useradd --create-home app && mkdir -p outputs/logs outputs/llm_cache /models && chown -R app /srv /models
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
# One worker per container: session memory is in process. Scale out with more containers once memory is in Redis.
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
