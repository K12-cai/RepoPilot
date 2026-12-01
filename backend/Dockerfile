FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv/backend
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 repopilot \
    && mkdir .data && chown repopilot:repopilot .data
COPY requirements.txt ./
RUN pip install -r requirements.txt
RUN mkdir managed-downloads && chown repopilot:repopilot managed-downloads
COPY app ./app
COPY scripts ./scripts
USER repopilot
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
