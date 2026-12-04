FROM python:3.11.9-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml .
RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    scipy==1.13.1 \
    pydantic==2.7.4 \
    pytest==8.2.2 \
    hypothesis==6.103.1

COPY src/ ./src/
COPY tests/ ./tests/
COPY data/ ./data/
COPY Makefile README.md SUBMISSION.md ./

CMD ["sh", "-c", "python -m pytest -q && python -m src.engine.cli --input data/sample_portfolio.json --output out/valuation_report.json --benchmark"]
