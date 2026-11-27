FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-qc.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-qc.txt

COPY . .
RUN useradd --create-home --uid 1000 qc \
    && mkdir -p /data /home/qc/.cache \
    && chown -R qc:qc /app /data /home/qc
USER qc

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "iad.qc.api:app", "--host", "0.0.0.0", "--port", "8000"]
