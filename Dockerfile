FROM python:3.11.9-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/
COPY data/ ./data/
COPY Makefile README.md SUBMISSION.md ./

CMD ["sh", "-c", "python -m pytest -q && python -m src.engine.cli --input data/sample_portfolio.json --output out/valuation_report.json --benchmark"]
