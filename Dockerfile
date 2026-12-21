FROM python:3.12-slim

WORKDIR /app

# tokpress is an optional compression layer the proxy will use if it can
# import it at runtime (see src/llm_relay/proxy/proxy.py -- ImportError
# is caught and the feature simply stays disabled). Its sources live
# outside this repository, so the Docker image ships without it; nothing
# else in the proxy depends on it.

# Resolve the build backend from pyproject.toml and build once with all notices.
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY src/ src/
RUN pip install --no-cache-dir ".[proxy,pg]"

# Data directory for SQLite DB
RUN mkdir -p /data

ENV LLM_RELAY_UPSTREAM=https://api.anthropic.com \
    LLM_RELAY_DB=/data/usage.db

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/_health')" || exit 1

CMD ["python", "-m", "uvicorn", "llm_relay.proxy.proxy:app", \
     "--host", "0.0.0.0", "--port", "8080", "--log-level", "info"]
