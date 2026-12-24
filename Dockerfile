FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml LICENSE README.md ./
COPY configs/ ./configs/
COPY src/ ./src/
COPY results/ ./results/

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

EXPOSE 8000

CMD ["uvicorn", "llm_bench.api:app", "--host", "0.0.0.0", "--port", "8000"]
