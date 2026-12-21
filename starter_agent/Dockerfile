FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY tai/ ./tai/
COPY starter_agent/ ./starter_agent/

RUN pip install --no-cache-dir .

ENV HOST=0.0.0.0 \
    PORT=8080 \
    STARTER_MODE=heuristic

EXPOSE 8080

CMD ["uvicorn", "starter_agent.server:app", "--host", "0.0.0.0", "--port", "8080"]
