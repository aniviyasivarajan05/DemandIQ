# Two images: `docker build --target api .` and `docker build --target dashboard .`
# .dockerignore lets in only the code and requirement files, never data, results or .env.
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN useradd --uid 10001 --create-home app
WORKDIR /app

FROM base AS api
# One thread per calculation and fewer memory pools: the same results with much less memory.
ENV OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2
COPY requirements-api.txt ./
RUN pip install -r requirements-api.txt
COPY demandiq ./demandiq
USER 10001
EXPOSE 8000
# /live does not ask the database, because restarting the API would not bring that back.
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 CMD ["python", "-c", \
  "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/api/v1/live', timeout=4)"]
CMD ["sh", "-c", "exec python -m uvicorn demandiq.api.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000} --no-server-header"]

FROM base AS dashboard
COPY requirements.txt ./
RUN pip install -r requirements.txt
COPY demandiq ./demandiq
COPY streamlit_app.py ./
COPY .streamlit/config.toml ./.streamlit/config.toml
USER 10001
EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 CMD ["python", "-c", \
  "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8501') + '/_stcore/health', timeout=4)"]
CMD ["sh", "-c", "exec python -m streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port ${PORT:-8501} --server.headless true"]
