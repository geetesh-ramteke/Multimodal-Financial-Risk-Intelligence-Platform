FROM python:3.11-slim
ARG INSTALL_NLP=false
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 gcc libpq-dev && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-nlp.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && if [ "$INSTALL_NLP" = "true" ]; then \
      pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
      && pip install --no-cache-dir transformers sentence-transformers; fi
COPY . .
EXPOSE 8000 8501
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
