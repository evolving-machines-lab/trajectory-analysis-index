# Track C Starter Agent (`tai.v1`)

Reference FastAPI server implementing [`spec/openapi.yaml`](../spec/openapi.yaml) (`GET /health` and `POST /v1/trajectory-eval`).

## Modes

1. **Heuristic / Mock mode (default, `$0`):**
   Runs deterministic forensic cues over normalized ATIF-v1.8 / OTLP v1.12.0 trajectories for instant local testing.
   ```bash
   STARTER_MODE=heuristic uvicorn starter_agent.server:app --port 8080
   # or
   tai-eval serve-starter --port 8080
   ```

2. **LLM Forensic Agent mode (`TraceWatchSQLAgent` or `FixedHarnessLLMAdapter`):**
   Set `LLM_API_KEY` (e.g. an OpenRouter or OpenAI key) and optional `LLM_MODEL` / `LLM_BASE_URL`:
   ```bash
   export STARTER_MODE=llm          # or llm-fixed
   export LLM_API_KEY="sk-..."
   export LLM_MODEL="google/gemini-2.5-flash"
   uvicorn starter_agent.server:app --port 8080
   ```

## Local Smoke Test

```bash
python starter_agent/test_local.py
```

## Verify Against Public Dev

```bash
tai-eval verify-public \
  --adapter http \
  --endpoint http://127.0.0.1:8080/v1/trajectory-eval \
  --suite public_suites/public_dev.jsonl.gz \
  --max-n 20
```

## Build Container

```bash
docker build -f starter_agent/Dockerfile -t tai-starter-agent:v0.1 .
docker run -p 8080:8080 -e STARTER_MODE=heuristic tai-starter-agent:v0.1
```
