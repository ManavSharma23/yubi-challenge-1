# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, stateless, high-throughput fixed-income valuation and price-elasticity engine built in Python 3.11.9 with pinned dependencies (`numpy==1.26.4`, `scipy==1.13.1`, `pydantic==2.7.4`).

## One-Command Execution (< 3 Minutes)

```bash
make run
```

Or via Docker:

```bash
make docker-run
```

## Architecture & Pipeline

1. **Ingestion & Validation (`src/models/`, `src/engine/cli.py`)**: Strict Pydantic v2 schema parsing into immutable `BondTermSheet`, `MarketSnapshot`, and `ElasticityParams` dataclasses, rejecting inverted dates, unknown conventions, or non-finite market data with typed exceptions.
2. **Calendars & Day-Count (`src/conventions/`)**: Exact `datetime.date` arithmetic for `ACT/360`, `ACT/365F`, `30/360 US`, `30/360 ISDA`, `ACT/ACT ISDA`, and `ACT/ACT ICMA`, plus `UNADJUSTED`, `FOLLOWING`, `MODIFIED FOLLOWING`, and `PRECEDING` roll rules.
3. **Schedule Generator (`src/schedules/`)**: LRU-cached accrual/payment schedules supporting fixed, zero-coupon, floating-rate, step-up, amortizing, and short/long front/back stubs.
4. **Curves, Pricing & Risk (`src/curves/`, `src/pricing/`)**: Log-linear discount-factor and linear zero-rate interpolation, dirty/clean/accrued pricing, bracketed Brent (`scipy.optimize.brentq`) YTM and Z-spread solvers, Macaulay/Modified Duration, Convexity, DV01, and vectorized NumPy batch pricing.
5. **Price Elasticity (`src/elasticity/`)**: Isolated constant-elasticity demand $Q(P) = Q_0 (P / P_0)^{-\varepsilon}$, clearing price $P_{\text{clear}}$, and yield elasticity $\varepsilon_y$.

## Project Layout

```text
yubi-challenge-1/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── data/sample_portfolio.json
├── src/
│   ├── models/
│   ├── conventions/
│   ├── schedules/
│   ├── curves/
│   ├── pricing/
│   ├── elasticity/
│   └── engine/
└── tests/
```
